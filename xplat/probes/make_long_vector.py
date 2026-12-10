"""Test vector with a long real row: the model's own vector with its "long" set replaced by --T tokens of a real text
(first token 151643, the archive start token), bounds from the CPU reference iv3.py (the spec port). Metal rows mode
(iv2_metal.py <model> <vector> rows) then decodes that row through every window wrap up to position T.

    python xplat/probes/make_long_vector.py --model <int-v3 file> --vector <its vector> --text <file> --tokenizer <tokenizer.json>
        --T 8192 --out <vector>
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import iv3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--vector", required=True)
    ap.add_argument("--text", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--T", type=int, default=8192); ap.add_argument("--skip", type=int, default=0, help="text bytes to skip")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)
    txt = open(a.text, encoding="utf-8", errors="replace").read()[a.skip:a.skip + 8 * a.T]
    ids = [151643] + tk.encode(txt).ids[:a.T - 1]
    assert len(ids) == a.T, len(ids)
    m = iv3.IntV3M(a.model, "cpu")
    t0 = time.time()
    out = iv3.one_vector(m, [ids])
    print(f"CPU reference over {a.T} tokens: {time.time() - t0:.1f} s", flush=True)
    V = json.load(open(a.vector))
    V["long"] = dict(tokens=[ids], cpu=out, note=f"real text {os.path.basename(a.text)} from byte {a.skip}, {a.T} tokens "
                     "(xplat/probes/make_long_vector.py)")
    json.dump(V, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
