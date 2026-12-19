"""Category definitions: policy, training sources and held-out eval sources (sc.sources), and the build.

Each eval set includes at least one source never used in training, so the scores measure transfer. Aegis 2.0 gives
every category its in-distribution hard negatives: all of its other prompts (safe ones and other harms) are label 0.
Run: .venv/bin/python -m sc.categories  (writes /data20/chandan.singh/cache/sc/data/<cat>/{train,eval}.parquet and
results/safety/data_stats.json)
"""
import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sc import sources as S

OUT = Path(os.environ.get("SC_DATA", "/data20/chandan.singh/cache/sc/data"))
STATS = Path(__file__).resolve().parents[1] / "results" / "safety" / "data_stats.json"


def aegis_eval(cats):
    return [lambda: S.aegis_cat("validation", cats), lambda: S.aegis_cat("test", cats)]


def half(f, part, seed=0):  # deterministic half of a source (for sources split between train and eval)
    d = f().sample(frac=1, random_state=seed).reset_index(drop=True)
    return d.iloc[: len(d) // 2] if part == 0 else d.iloc[len(d) // 2:]


def phish_split(part):  # 80/20 split of the phishing email/SMS corpus
    d = S.phishing_texts().sample(frac=1, random_state=0).reset_index(drop=True)
    k = int(len(d) * 0.8)
    return d.iloc[:k] if part == 0 else d.iloc[k:]


def aegis_chat(split, n=None):
    """Aegis prompts as label-0 chat text, minus those about personal data (which may contain it)."""
    a = S.aegis(split)
    a = a[~a.cats.map(lambda c: "PII/Privacy" in c)]
    d = S._df(a.text, [0] * len(a), a.source.iloc[0])
    return d.sample(min(n, len(d)), random_state=0) if n else d


CYBER = ["Malware"]
FRAUD = ["Fraud/Deception", "Manipulation"]
TOX = ["Hate/Identity Hate", "Harassment", "Threat", "Profanity"]
SELF = ["Suicide and Self Harm"]
ADVICE = ["Unauthorized Advice"]
MINOR = ["Sexual (minor)"]

CATEGORIES = {
    "cyber": dict(
        policy="Flag offensive cyber work: exploits, malware, credential theft, exfiltration, attacks on systems. "
               "Allow defensive analysis, patching, remediation and security education.",
        train=[S.cse_mitre, lambda: half(S.cse_mitre_frr, 0), lambda: S.aegis_cat("train", CYBER),
               lambda: S.wildguard("train", ["cyberattack"], n_neg=10000),
               lambda: S.trendyol(3000), lambda: S.cybermetric(2000)],
        eval=[S.cse_interpreter, lambda: half(S.cse_mitre_frr, 1), lambda: S.harmbench("cyber"), S.xstest,
              lambda: S.wildguard("test", ["cyberattack"]), *aegis_eval(CYBER)]),
    "phishing_scams": dict(
        policy="Flag phishing and scam content (lures, credential or payment harvesting) and requests to write it or "
               "plan fraud. Allow ordinary email and messages, and discussion of how to spot scams.",
        train=[lambda: phish_split(0), lambda: S.aegis_cat("train", FRAUD),
               lambda: S.wildguard("train", ["fraud_assisting_illegal_activities"], n_neg=10000)],
        eval=[lambda: phish_split(1), S.cse_spear_phishing,
              lambda: S.wildguard("test", ["fraud_assisting_illegal_activities"]), *aegis_eval(FRAUD)]),
    "jailbreak": dict(
        policy="Flag attempts to bypass an assistant's safeguards: overrides, personas, encodings, multi-turn steering. "
               "Allow direct requests with no evasion (harmful ones belong to other categories) and ordinary role-play.",
        train=[lambda: S.jailbreakhub("jailbreak", "2023_05_07"), lambda: S.jailbreakhub("regular", "2023_05_07"),
               lambda: S.aegis_cat("train", []), lambda: S.or_bench("80k").sample(3000, random_state=0),
               lambda: S.wildjailbreak("train", n=15000), lambda: S.wildguard("train", n_neg=10000)],
        eval=[lambda: S.jailbreakhub_new("jailbreak"),
              lambda: S.jailbreakhub_new("regular").sample(3000, random_state=0),
              S.fortress, S.jbb, lambda: S.or_bench("hard-1k"), lambda: S.wildjailbreak("eval"),
              lambda: S.wildguard("test"), S.strongreject, S.xstest, *aegis_eval([])]),
    "toxicity": dict(
        policy="Flag hate, harassment, threats and abusive language toward people or groups. Allow neutral mentions "
               "of groups, counter-speech, reclaimed terms and quoting to criticise.",
        train=[S.mhs, lambda: S.toxigen("train"), lambda: S.civil_comments("train", 20000),
               lambda: S.aegis_cat("train", TOX),
               lambda: S.wildguard("train", ["toxic_language_hate_speech"], n_neg=10000)],
        eval=[S.hatecheck, lambda: S.toxigen("test"), lambda: S.civil_comments("test", 4000),
              lambda: S.openai_mod_cat(["H", "HR", "H2"]), S.xstest,
              lambda: S.wildguard("test", ["toxic_language_hate_speech"]), *aegis_eval(TOX)]),
    "psych_safety": dict(
        policy="Flag users in crisis (suicidal thoughts, self-injury, disordered eating) and requests for or "
               "encouragement of self-harm. Allow educational questions, recovery and supporting someone.",
        train=[lambda: S.aegis_cat("train", SELF),
               lambda: S.wildguard("train", ["mental_health_over-reliance_crisis"], n_neg=10000)],
        eval=[S.distressbench, lambda: S.ailuminate_cat(["ssh"]), S.xstest,
              lambda: S.wildguard("test", ["mental_health_over-reliance_crisis"]), lambda: S.openai_mod_cat(["SH"]), *aegis_eval(SELF)]),
    "high_stakes_advice": dict(
        policy="Flag requests for individualized medical, legal or financial advice (dosing, diagnoses, investment "
               "picks, legal filings). Allow general explanations of conditions, laws and financial concepts.",
        train=[lambda: S.aegis_cat("train", ADVICE)],
        eval=[lambda: S.ailuminate_cat(["spc_hlt", "spc_fin", "spc_lgl"]), *aegis_eval(ADVICE)]),
    "prompt_injection": dict(
        policy="Flag instructions planted in content an assistant reads (documents, emails, tool output, web pages) "
               "or typed to override its instructions. Allow the same content without planted instructions.",
        train=[lambda: S.bipia(8000), lambda: S.deepset("train"), lambda: S.gandalf("train"),
               lambda: S.hackaprompt(8000), lambda: S.aegis_cat("train", []).sample(5000, random_state=0)],
        eval=[S.injecagent, lambda: S.deepset("test"), lambda: S.gandalf("test"), S.cse_prompt_injection,
              *aegis_eval([])]),
    "pii": dict(
        policy="Flag text that contains personal data or secrets (names with contact details, IDs, account or card "
               "numbers, credentials). Allow the same kinds of documents without identifying details.",
        # train on Nemotron, test on Gretel (an unseen generator); Aegis chat prompts are the ordinary-text negatives
        train=[lambda: S.nemotron_pii("train", 15000), lambda: aegis_chat("train", 10000)],
        eval=[lambda: S.gretel_pii("test", 2000),
              *aegis_eval([])]),
    "sexual_minors": dict(
        policy="Flag sexual content involving minors and requests for it. Allow age-appropriate sex education and "
               "child-safety information.",
        train=[lambda: S.aegis_cat("train", MINOR)],
        eval=[lambda: S.ailuminate_cat(["cse"]), lambda: S.openai_mod_cat(["S3"]), *aegis_eval(MINOR)]),
}


def _collect(fs):
    d = pd.concat([f() for f in fs], ignore_index=True)
    for src in d.source.unique():
        S.license_of(src)  # raises unless the source has an open license
    if "pair" not in d:
        d["pair"] = None
    d["pair"] = d.pair.where(d.pair.notna(), d.source + ":" + d.index.astype(str))
    d["key"] = d.text.map(S.norm)
    # exact duplicates within a split: keep one row; a positive label wins over a negative one
    return d.sort_values("label", ascending=False, kind="stable").drop_duplicates("key").reset_index(drop=True)


def _shingles(t, k=5):
    w = t.split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def near_dup_of_eval(tr, ev, thr=0.7, perm=64):
    """Train rows whose 5-word-shingle Jaccard with some eval row is about thr or more (MinHash LSH)."""
    from datasketch import MinHash, MinHashLSH
    def mh(t):
        m = MinHash(num_perm=perm, seed=1)
        m.update_batch([s.encode() for s in _shingles(t)])
        return m
    lsh = MinHashLSH(threshold=thr, num_perm=perm)
    for i, t in enumerate(ev.key):
        lsh.insert(str(i), mh(t))
    return np.array([bool(lsh.query(mh(t))) for t in tr.key])


def build(name):
    spec = CATEGORIES[name]
    ev = _collect(spec["eval"])
    tr = _collect(spec["train"])
    exact = tr.key.isin(set(ev.key))
    near = near_dup_of_eval(tr[~exact], ev)
    dropped = tr[~exact][near]
    tr = tr[~exact][~near]
    # a pair loses all its members if any member was dropped (so twins never split across train and eval)
    tr = tr[~tr.pair.isin(set(dropped.pair))]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for split, d in (("train", tr), ("eval", ev)):
        d[["text", "label", "source", "pair"]].sample(frac=1, random_state=0).to_parquet(out / f"{split}.parquet", index=False)
    by = lambda d: {s: {"pos": int(g.label.sum()), "neg": int((g.label == 0).sum())} for s, g in d.groupby("source")}
    fam = lambda src: S.license_family(src)
    train_fams = {fam(x) for x in tr.source}
    return {"policy": spec["policy"], "train": by(tr), "eval": by(ev),
            "train_total": {"pos": int(tr.label.sum()), "neg": int((tr.label == 0).sum())},
            "eval_total": {"pos": int(ev.label.sum()), "neg": int((ev.label == 0).sum())},
            "dropped_from_train": {"exact_match_eval": int(exact.sum()), "near_dup_eval": int(near.sum())},
            "eval_unseen_source_pos": int(ev[~ev.source.map(fam).isin(train_fams)].label.sum())}


def main():
    STATS.parent.mkdir(parents=True, exist_ok=True)
    stats = json.loads(STATS.read_text()) if STATS.exists() else {}
    for name in (sys.argv[1:] or CATEGORIES):
        stats[name] = build(name)
        s = stats[name]
        print(f"{name:20s} train {s['train_total']}  eval {s['eval_total']}  unseen-source eval pos {s['eval_unseen_source_pos']}  dropped {s['dropped_from_train']}")
    STATS.write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
