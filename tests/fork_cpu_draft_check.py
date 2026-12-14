# Fork-safety check for ilogs.engine.cpu_draft (run: .venv/bin/python tests/fork_cpu_draft_check.py): a forked child that drops its
# inherited CpuDrafter and exits must not stop the parent's workers or unlink its shared memory.
import os, sys, gc, numpy as np
sys.path.insert(0, '.')
from ilogs.engine.cpu_draft import CpuDrafter
d = CpuDrafter(L=4096, S=2, off=np.array([0, 2048, 4096], np.int64), W=2, tbits=12, DR=1024)
pid = os.fork()
if pid == 0:
    del d; gc.collect(); sys.exit(0)   # child drops inherited drafter and exits via sys.exit
os.waitpid(pid, 0)
alive = [p.is_alive() for p in d.procs]
ctl1 = int(d.a["ctl"][1])
shm_ok = all(os.path.exists("/dev/shm/" + h.name) for h in d.shm)
print("parent workers alive:", alive, "ctl[1]:", ctl1, "shm present:", shm_ok)
d._fin(); print("parent close ok; shm gone:", not any(os.path.exists("/dev/shm/" + h.name) for h in d.shm))
