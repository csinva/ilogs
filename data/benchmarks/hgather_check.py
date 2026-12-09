"""Compact head (ILOGS_HGATHER) check: identical logits and row max as the masked full head, and its time per call."""
import sys, torch, numpy as np
sys.path.insert(0, "/data/chandan.singh/misc/ilogs")
import ilogs.engine_intv3 as E
from ilogs import versions
from ilogs.engine_coder import EngineCoder
V = versions.VERSIONS["ilogs-gpu-v15.4"]
c = EngineCoder(V["model"], **dict(V["coder"], segment=4096, kv_gb=4.0))
eng = c.eng; g = torch.Generator().manual_seed(0)
for frac in (0.066, 0.41):
    present = (torch.rand(eng.V, generator=g) < frac).numpy(); present[:300] = True
    eng.vmask = torch.from_numpy(present.astype(np.int8)).cuda()
    for R in (1, 7, 700, 16384):
        x = torch.randint(-3000, 3000, (R, 1024), generator=g, dtype=torch.int64).cuda()
        E.HGATHER = False; y0, t0 = eng.head_logits(x, out=torch.empty(R, eng.V, dtype=torch.int32, device="cuda"), tmax=True)
        E.HGATHER = True; buf = torch.full((R, eng.V), 12345, dtype=torch.int32, device="cuda")
        y1, t1 = eng.head_logits(x, out=buf, tmax=True)
        same = torch.equal(y0, y1) and torch.equal(t0.amax(-1), t1.amax(-1))
        torch.cuda.synchronize(); import time
        for flag in (False, True):
            E.HGATHER = flag; torch.cuda.synchronize(); t = time.time()
            for _ in range(5): eng.head_logits(x, out=buf, tmax=True)
            torch.cuda.synchronize(); print(f"  frac {frac} R {R} gather={flag}: {(time.time()-t)/5*1e3:.3f} ms")
        print("frac", frac, "R", R, "identical", same, flush=True)
        assert same
print("HEAD CHECK OK")
