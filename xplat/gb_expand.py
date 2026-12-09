"""Copy expansion of the v15 GB archive (mirror of ilogs/gb_archive.py expand, main 9fec25c) for the Mac decoder: after
the residual segments of every input are decoded (iv2_unzip.decode_spec, unchanged), the whole archive's token stream G is
rebuilt from the residual tokens and the copy list (target i, source j < i, length L; targets in order), then split by the
stored per-input token counts. numpy only, no ilogs import. Only the expansion is mirrored: the GB header may still change.

    python xplat/gb_expand.py --test [--main <ilogs checkout>]     # random copy lists, equal to main's expand
"""
import numpy as np


def expand(res, copies, total):
    """G int32 [total] from the residual tokens res and copies int64 [k, 3] (i, j, L)."""
    res = np.asarray(res, dtype=np.int32)
    out = np.empty(total, dtype=np.int32)
    o = p = 0
    for i, j, L in np.asarray(copies, dtype=np.int64).reshape(-1, 3).tolist():
        need = i - o
        if need < 0 or p + need > len(res) or not 0 <= j < i or i + L > total:
            raise ValueError("bad GB copy")
        out[o:i] = res[p:p + need]; p += need
        if j + L <= i:
            out[i:i + L] = out[j:j + L]
        else:                                    # the source overlaps the target: in steps of the distance
            d = i - j
            for q in range(0, L, d):
                n = min(d, L - q)
                out[i + q:i + q + n] = out[j + q:j + q + n]
        o = i + L
    if total - o != len(res) - p:
        raise ValueError("GB residual length mismatch")
    out[o:] = res[p:]
    return out


def split(G, counts):
    """Per-input token lists from G and the stored per-input token counts."""
    offs = np.concatenate([[0], np.cumsum(np.asarray(counts, dtype=np.int64))])
    if offs[-1] != len(G):
        raise ValueError("GB token counts do not sum to the archive length")
    return [G[offs[k]:offs[k + 1]].tolist() for k in range(len(counts))]


def _random_case(rng, total):
    """A valid (res, copies, G) triple: random tokens, then copies (some overlapping) cut out of G."""
    G = rng.integers(0, 151669, total).astype(np.int32)
    copies, i = [], int(rng.integers(1, 64))
    while i < total - 1:
        L = int(rng.integers(1, 300))
        if i + L > total:
            break
        j = int(rng.integers(max(0, i - 5000), i))
        for q in range(L):                       # make G consistent with the copy (overlap included)
            G[i + q] = G[j + q]
        copies.append((i, j, L))
        i += L + int(rng.integers(0, 400))
    keep = np.ones(total, dtype=bool)
    for i, _, L in copies:
        keep[i:i + L] = False
    return G[keep], np.array(copies, dtype=np.int64).reshape(-1, 3), G


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--main", default=None, help="ilogs checkout: also compare with its gb_archive.expand")
    a = ap.parse_args()
    if a.test:
        ref = None
        if a.main:
            sys.path.insert(0, a.main)
            from ilogs.gb_archive import expand as ref
        rng = np.random.default_rng(0)
        n = 0
        for total in [1, 2, 100, 5000, 200000, 1000000]:
            for _ in range(5):
                res, cp, G = _random_case(rng, total)
                out = expand(res, cp, total)
                assert np.array_equal(out, G), "expand != G"
                if ref is not None:
                    assert np.array_equal(ref(res, cp, total), out), "differs from main"
                n += 1
        counts = [3, 0, 7]
        assert split(np.arange(10, dtype=np.int32), counts) == [[0, 1, 2], [], [3, 4, 5, 6, 7, 8, 9]]
        print(f"GB_EXPAND_OK ({n} random cases{', equal to main' if ref else ''})")
