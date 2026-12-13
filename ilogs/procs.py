"""Whether this process may start multiprocessing workers.

multiprocessing refuses to start any child from a daemonic process ("daemonic processes are not allowed to have
children"), and every multiprocessing.Pool worker is daemonic, so ilogs called from a Pool worker must not fork. Each place
the engine starts worker processes asks can_fork() and, when it is False, falls back to a path that gives the same bytes:
the CPU drafter is skipped (its drafts only change speed), the CPU pools (cpu_par, fields_par, gb_fields scans, tok_seg)
run serially in this process, the streaming unzip helper and gb_multi's prep pipelining are off.
ILOGS_NO_FORK=1 forces the fallback (tests, or callers that do not want child processes).
"""
import multiprocessing as mp
import os


def can_fork():
    """False in a daemonic process (a multiprocessing.Pool worker) or with ILOGS_NO_FORK=1."""
    if os.environ.get("ILOGS_NO_FORK", "0") == "1":
        return False
    return not mp.current_process().daemon
