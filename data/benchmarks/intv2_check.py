"""ilogs-int-v2 on the CUDA integer kernels (ilogs/engine_intv2.py) against the finetune session's test vector
(data/agent_logs/results/v11/int_v2_test_vector.json from ilogs/finetune/intv2_ref.py): per-layer residual hashes, logits and
CDF bounds must be equal; also times the forward against the int64 reference on CUDA. Writes
data/benchmarks/results/v11_int/intv2_check.json."""
import json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine_intv2 import IntV2Cuda  # noqa: E402
from ilogs.finetune.intv2_ref import IntV2, one_vector  # noqa: E402


def main():
    V = json.load(open(ROOT / "data/agent_logs/results/v11/int_v2_test_vector.json"))
    m = IntV2Cuda(V["model"])
    res = {}
    for name in ("short", "long"):
        ref = V[name].get("cuda") or V[name]["cpu"]
        torch.cuda.synchronize(); t0 = time.time()
        got = one_vector(m, V[name]["tokens"])
        torch.cuda.synchronize(); t = time.time() - t0
        lay = [a == b for a, b in zip(got["residual_after_layers"], ref["residual_after_layers"])]
        r = dict(layers_equal=sum(lay), layers=len(lay), first_diff=lay.index(False) if False in lay else None,
                 logits_equal=got["logits"] == ref["logits"], bounds_equal=got["bounds"] == ref["bounds"], seconds=t)
        res[name] = r; print(name, r, flush=True)
    del m; torch.cuda.empty_cache()
    r0 = IntV2(V["model"], "cuda")
    for name in ("short", "long"):
        torch.cuda.synchronize(); t0 = time.time(); one_vector(r0, V[name]["tokens"]); torch.cuda.synchronize()
        res[name]["ref_seconds"] = time.time() - t0; print(name, "ref", res[name]["ref_seconds"], flush=True)
    o = ROOT / "data/benchmarks/results/v11_int"; o.mkdir(parents=True, exist_ok=True)
    (o / "intv2_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
