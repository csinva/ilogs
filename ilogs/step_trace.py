"""Sync-free kernel trace of a few windows of vLLM steps (report 01b Sec. 1, v3 profile).

ILOGS_PROFILE=1 syncs the GPU around each coder stage, which removes the host/GPU overlap that v3 depends on. This trace
adds no sync inside a window: torch.profiler records the CUDA kernels (CUPTI) of ILOGS_TRACE_N steps starting at each step number in ILOGS_TRACE_AT (comma separated), per phase ("zip": one forward
of the zip hook; "unzip": one call of the unzip logits processor) and per generate() call. Each window writes
<ILOGS_TRACE>/<tag>_<phase><call>_at<step>.json: wall ms per step (window wall time / steps, one sync at each end),
GPU busy ms per step (union of kernel intervals), and per kernel name the total ms and launches. Kernels replayed from
CUDA graphs are not recorded (the container's kineto does not trace graph nodes), so for a full kernel breakdown run with
CUDA graphs off (runtime enforce_eager) and take the wall time from a run with graphs.

Every generate() call also writes <tag>_<phase><call>_timeline.json (no profiler, negligible cost): per block of 16 steps,
the host time at its end (s since the call began), the summed requests and summed logits rows (zip: tokens). vLLM runs at
most one step ahead of the host, so the block times follow the GPU; the timeline shows the ramp, steady state and tail
of a batch (steady-state tokens/s estimates the time per byte of inputs too large to run).

    ILOGS_TRACE=dir ILOGS_TRACE_AT=300,4000 ILOGS_TRACE_N=40 python ...   (ILOGS_TRACE_TAG: file name prefix, set per run by
    data/benchmarks/vllm_long_bench.py)
"""
import json
import os
import time

import torch

DIR = os.environ.get("ILOGS_TRACE")
AT = [int(x) for x in os.environ.get("ILOGS_TRACE_AT", "300").split(",") if x]
N = int(os.environ.get("ILOGS_TRACE_N", "40"))
_calls = {}   # phase -> generate() calls seen
_state = {}   # phase -> {"n": steps in this call, "prof": profiler or None, "t0", "at", timeline fields}
BLOCK = 16


def begin(phase):
    """Before each generate() call of a phase."""
    if DIR:
        _end_window(phase)
        _calls[phase] = _calls.get(phase, 0) + 1
        _state[phase] = {"n": 0, "prof": None, "start": time.perf_counter(), "tl": [], "acc": [0, 0]}


def step(phase, reqs=0, rows=0):
    """Once per step of a phase (called from the coder's hooks): reqs requests in the step, rows logits rows."""
    if not DIR:
        return
    s = _state.setdefault(phase, {"n": 0, "prof": None, "start": time.perf_counter(), "tl": [], "acc": [0, 0]})
    s["n"] += 1
    s["acc"][0] += reqs
    s["acc"][1] += rows
    if s["n"] % BLOCK == 0:
        s["tl"].append([round(time.perf_counter() - s["start"], 4), s["acc"][0], s["acc"][1]])
        s["acc"] = [0, 0]
    if s["prof"] is not None and s["n"] == s["at"] + N:
        _end_window(phase)
    elif s["prof"] is None and s["n"] in AT:
        torch.cuda.synchronize()
        p = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
        p.start()
        s.update(prof=p, at=s["n"], t0=time.perf_counter())


def end(phase):
    """After each generate() call: closes a window cut short by the end of the call, writes the timeline."""
    if DIR:
        _end_window(phase)
        s = _state.get(phase)
        if s and s["n"]:
            tl = s["tl"] + ([[round(time.perf_counter() - s["start"], 4)] + s["acc"]] if s["n"] % BLOCK else [])
            os.makedirs(DIR, exist_ok=True)
            with open(os.path.join(DIR, f"{os.environ.get('ILOGS_TRACE_TAG', 'run')}_{phase}{_calls.get(phase, 0)}_timeline.json"), "w") as f:
                json.dump({"phase": phase, "steps": s["n"], "block": BLOCK, "cols": ["t_s", "reqs", "rows"], "blocks": tl}, f)


def _end_window(phase):
    s = _state.get(phase)
    if not s or s.get("prof") is None:
        return
    torch.cuda.synchronize()
    wall = time.perf_counter() - s["t0"]
    p, steps = s["prof"], s["n"] - s["at"]
    p.stop()
    s["prof"] = None
    iv, kern = [], {}
    for e in p.profiler.kineto_results.events():
        if e.device_type() != torch.autograd.DeviceType.CUDA:
            continue
        name = e.name()
        a, d = e.start_ns(), e.duration_ns()
        iv.append((a, a + d))
        k = kern.setdefault(name[:160], [0.0, 0])
        k[0] += d / 1e6
        k[1] += 1
    iv.sort()
    busy, cur = 0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur:
                busy += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        busy += cur[1] - cur[0]
    steps = max(steps, 1)
    out = {"phase": phase, "call": _calls.get(phase, 0), "at": s["at"], "steps": steps,
           "wall_ms_per_step": 1000 * wall / steps, "gpu_busy_ms_per_step": busy / 1e6 / steps,
           "kernels": {k: {"ms_per_step": v[0] / steps, "launches_per_step": v[1] / steps}
                       for k, v in sorted(kern.items(), key=lambda kv: -kv[1][0])}}
    os.makedirs(DIR, exist_ok=True)
    with open(os.path.join(DIR, f"{os.environ.get('ILOGS_TRACE_TAG', 'run')}_{phase}{out['call']}_at{s['at']}.json"), "w") as f:
        json.dump(out, f, indent=1)
