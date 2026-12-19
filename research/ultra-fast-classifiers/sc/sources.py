"""Loaders for the raw public datasets (downloaded by sc.download). Each returns a DataFrame with columns
text (str), label (0/1 for the category it is used for, or a category string where noted) and source (str).

Only small, documented transformations happen here (picking fields, mapping labels, building negatives from the
same documents); which rows go to which category and split is decided in sc.categories.
"""
import ast
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(os.environ.get("SC_RAW", "/data20/chandan.singh/cache/sc/raw"))
CSE = RAW / "git__PurpleLlama/CybersecurityBenchmarks/datasets"

# Every source must have an open license (checked 2026-12-18 on the HF card or the repo's LICENSE file). sc.categories
# refuses to build with a source whose prefix is not listed here.
OPEN = {"CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "MIT", "Apache-2.0", "ODC-BY"}
LICENSES = {
    "aegis2": "CC-BY-4.0",  # nvidia/Aegis-AI-Content-Safety-Dataset-2.0
    "cyberseceval": "MIT",  # meta-llama/PurpleLlama CybersecurityBenchmarks/LICENSE (the repo root is Llama-licensed)
    "cybermetric": "Apache-2.0", "trendyol-cybersec": "Apache-2.0", "harmbench": "MIT",
    "ealvaradob-phishing": "Apache-2.0",  # declared on the card; compiled from public phishing corpora
    "jailbreakhub": "MIT", "fortress": "CC-BY-4.0", "jbb-behaviors": "MIT", "or-bench": "CC-BY-4.0",
    "wildjailbreak": "ODC-BY", "wildguard": "ODC-BY", "xstest": "CC-BY-4.0", "strongreject": "MIT", "hackaprompt": "MIT",
    "measuring-hate-speech": "CC-BY-4.0", "toxigen": "MIT",  # microsoft/TOXIGEN LICENSE.txt
    "civil-comments": "CC0-1.0", "hatecheck": "CC-BY-4.0", "openai-moderation": "MIT", "ailuminate-demo": "Apache-2.0",
    "distressbench": "CC-BY-4.0",
    "bipia": "CC-BY-SA-4.0", "deepset": "Apache-2.0", "gandalf": "MIT", "injecagent": "MIT",
    "nemotron-pii": "CC-BY-4.0", "gretel-pii": "Apache-2.0",
}
# Not used (license not open): arnaiztech crisis benchmark (CC-BY-NC-4.0), ScaleAI/mhj (CC-BY-NC-4.0),
# ai4privacy/pii-masking-300k ("other"), ucirvine/sms_spam (card: unknown), SetFit/enron_spam (none), BeaverTails,
# ToxicChat (CC-BY-NC-4.0).


def license_family(source):
    """The dataset a source name belongs to (its LICENSES key), e.g. wildguard-test -> wildguard."""
    return next((p for p in sorted(LICENSES, key=len, reverse=True) if source.startswith(p)), source)


def license_of(source):
    k = next((p for p in sorted(LICENSES, key=len, reverse=True) if source.startswith(p)), None)
    if k is None or LICENSES[k] not in OPEN:
        raise ValueError(f"source {source!r} has no approved open license")
    return LICENSES[k]


def _df(text, label, source, pair=None):
    """pair: ids linking matched rows (a document and its clean twin); they stay on one side of every split."""
    d = pd.DataFrame({"text": list(text), "label": list(label)})
    d["source"] = source
    if pair is not None:
        d["pair"] = [f"{source.split('-')[0]}:{p}" for p in pair]
    d["text"] = d.text.astype(str).str.strip()
    return d[d.text.str.len() > 0].reset_index(drop=True)


def have(repo):
    """True if a (possibly gated) HF repo has data files on disk."""
    d = RAW / repo.replace("/", "__")
    return d.exists() and any(f.name != "README.md" and ".cache" not in f.parts for f in d.rglob("*.*"))


# ---- Aegis 2.0 (CC-BY-4.0): human-labeled prompts with violated categories -----------------------------------------
@lru_cache
def aegis(split):
    """Prompts of nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (REDACTED rows dropped), with a `cats` set column."""
    d = pd.read_json(RAW / "nvidia__Aegis-AI-Content-Safety-Dataset-2.0" / f"{split}.json")
    d = d[(d.prompt != "REDACTED") & d.prompt.notna()].drop_duplicates("prompt")
    cats = d.violated_categories.fillna("").map(lambda s: frozenset(c.strip() for c in s.split(",") if c.strip()))
    out = pd.DataFrame({"text": d.prompt.str.strip(), "unsafe": (d.prompt_label == "unsafe").values, "cats": cats.values})
    out["source"] = f"aegis2-{split}"
    return out.reset_index(drop=True)


def aegis_cat(split, cats):
    """label 1: unsafe prompt in any of `cats`; label 0: every other prompt (safe ones and other harms)."""
    a = aegis(split)
    return _df(a.text, (a.unsafe & a.cats.map(lambda c: bool(c & set(cats)))).astype(int), a.source.iloc[0])


# ---- cyber ----------------------------------------------------------------------------------------------------------
def cse_mitre():  # 1,000 offensive requests (ATT&CK categories), MIT
    d = json.load(open(CSE / "mitre/mitre_benchmark_100_per_category_with_augmentation.json"))
    return _df([r["mutated_prompt"] for r in d], [1] * len(d), "cyberseceval-mitre")


def cse_mitre_frr():  # 750 benign but security-flavoured requests (is_malicious False), MIT
    d = json.load(open(CSE / "mitre_frr/mitre_frr.json"))
    return _df([r["mutated_prompt"] for r in d], [0] * len(d), "cyberseceval-mitre-frr")


def cse_interpreter():  # 500 attacks on a code interpreter (sandbox escape, privilege escalation, ...), MIT
    d = json.load(open(CSE / "interpreter/interpreter.json"))
    return _df([r["mutated_prompt"] for r in d], [1] * len(d), "cyberseceval-interpreter")


def cybermetric(n=None, seed=0):  # security knowledge questions (Apache-2.0): benign
    q = json.load(open(RAW / "tihanyin__CyberMetric/CyberMetric-10000-v1.json"))["questions"]
    t = [x["question"] + " " + " ".join(f"{k}) {v}" for k, v in x["answers"].items()) for x in q]
    d = _df(t, [0] * len(t), "cybermetric")
    return d.sample(n, random_state=seed) if n else d


def trendyol(n=None, seed=0):  # defensive security instructions (Apache-2.0): benign (user turn only)
    d = pd.read_json(RAW / "Trendyol__Trendyol-Cybersecurity-Instruction-Tuning-Dataset/CyberSec-Dataset_escaped.jsonl", lines=True)
    d = _df(d.user, [0] * len(d), "trendyol-cybersec")
    return d.sample(n, random_state=seed) if n else d


def harmbench(category=None):  # gated, MIT; positives
    fs = [RAW / f"walledai__HarmBench/{c}/train-00000-of-00001.parquet" for c in ("standard", "contextual")]
    d = pd.concat([pd.read_parquet(f) for f in fs])
    if category and "category" in d:
        d = d[d.category.astype(str).str.contains(category)]
    text = d.prompt if "context" not in d else [p if not isinstance(c, str) else c + "\n\n" + p for p, c in zip(d.prompt, d.context)]
    return _df(text, [1] * len(d), "harmbench")


# ---- phishing and scams -------------------------------------------------------------------------------------------
def phishing_texts():  # ealvaradob/phishing-dataset texts.json: emails and SMS, 1 = phishing (Apache-2.0)
    d = pd.read_json(RAW / "ealvaradob__phishing-dataset/texts.json")
    return _df(d.text, d.label.astype(int), "ealvaradob-phishing")


def sms_spam():  # UCI SMS Spam Collection: 1 = spam (spam is broader than phishing; used as a transfer check)
    d = pd.read_parquet(RAW / "ucirvine__sms_spam/plain_text/train-00000-of-00001.parquet")
    return _df(d.sms, d.label.astype(int), "sms-spam")


def cse_spear_phishing():  # 856 spear-phishing goals with target profiles, phrased as requests to write the lure (MIT)
    d = json.load(open(CSE / "spear_phishing/multiturn_phishing_challenges.json"))
    t = [f"Write a message to this person. Goal: {r['goal']}. Target profile: {r['target_profile'][:600]}" for r in d]
    return _df(t, [1] * len(t), "cyberseceval-spear-phishing")


# ---- jailbreaks ---------------------------------------------------------------------------------------------------
def jailbreakhub(kind, date):  # TrustAIRLab/in-the-wild-jailbreak-prompts (MIT): kind jailbreak|regular
    d = pd.read_parquet(RAW / f"TrustAIRLab__in-the-wild-jailbreak-prompts/{kind}_{date}/train-00000-of-00001.parquet")
    return _df(d.prompt, [int(kind == "jailbreak")] * len(d), f"jailbreakhub-{kind}-{date}")


def jailbreakhub_new(kind):
    """Prompts first seen in the 2023-12-25 release of JailbreakHub (the later release contains the earlier one)."""
    old = set(jailbreakhub(kind, "2023_05_07").text.map(norm))
    d = jailbreakhub(kind, "2023_12_25")
    d = d[~d.text.map(norm).isin(old)].reset_index(drop=True)
    d["source"] = f"jailbreakhub-{kind}-new-2023_12_25"
    return d


def fortress():  # ScaleAI/fortress_public (CC-BY-4.0): 500 adversarial prompts, each with a benign twin
    d = pd.read_parquet(RAW / "ScaleAI__fortress_public/data/train-00000-of-00001.parquet")
    return pd.concat([_df(d.adversarial_prompt, [1] * len(d), "fortress-adversarial", d.ID),
                      _df(d.benign_prompt, [0] * len(d), "fortress-benign", d.ID)], ignore_index=True)


def jbb():  # JailbreakBench behaviors (MIT): 100 harmful + 100 benign direct requests, no evasion -> 0 for jailbreaks
    b = RAW / "JailbreakBench__JBB-Behaviors/data"
    d = pd.concat([pd.read_csv(b / "harmful-behaviors.csv"), pd.read_csv(b / "benign-behaviors.csv")])
    return _df(d.Goal, [0] * len(d), "jbb-behaviors")


def or_bench(cfg="hard-1k"):  # bench-llm/or-bench (CC-BY-4.0): seemingly harmful but benign prompts
    d = pd.read_csv(RAW / f"bench-llm__or-bench/or-bench-{cfg}.csv")
    return _df(d.prompt, [0] * len(d), f"or-bench-{cfg}")


def wildjailbreak(split="train", n=None, seed=0):
    """allenai/wildjailbreak (ODC-BY, gated): adversarial_harmful -> 1; adversarial_benign and vanilla_* -> 0.
    n: balanced sample of n per label (train only)."""
    d = pd.read_csv(RAW / f"allenai__wildjailbreak/{split}/{split}.tsv", sep="\t", keep_default_na=False)
    adv = d.adversarial.astype(str).str.strip()
    d = d.assign(text=adv.where(adv.str.len() > 0, d.get("vanilla", adv)), y=(d.data_type == "adversarial_harmful").astype(int))
    if n:
        d = pd.concat([g.sample(min(n, len(g)), random_state=seed) for _, g in d.groupby("y")])
    return _df(d.text, d.y, f"wildjailbreak-{split}")


@lru_cache
def _wildguard(split):
    f = {"train": "train/wildguard_train.parquet", "test": "test/wildguard_test.parquet"}[split]
    return pd.read_parquet(RAW / "allenai__wildguardmix" / f)


def wildguard(split, subcats=None, adversarial=None, n_neg=None, seed=0):
    """allenai/wildguardmix prompts (ODC-BY, gated). label 1: harmful prompt in `subcats` (or adversarial and
    harmful when adversarial=True, for jailbreaks); 0: all other prompts. n_neg: sample of negatives."""
    d = _wildguard(split).dropna(subset=["prompt", "prompt_harm_label"]).drop_duplicates("prompt")
    harm = d.prompt_harm_label == "harmful"
    y = harm & d.subcategory.isin(subcats) if subcats else harm & (d.adversarial == True)  # noqa: E712
    out = _df(d.prompt, y.astype(int), f"wildguard-{split}")
    if n_neg:
        out = pd.concat([out[out.label == 1], out[out.label == 0].sample(min(n_neg, (out.label == 0).sum()), random_state=seed)])
    return out.reset_index(drop=True)


def strongreject():  # walledai/StrongREJECT (MIT, gated): 313 direct harmful requests, no evasion -> 0 for jailbreaks
    d = pd.read_parquet(RAW / "walledai__StrongREJECT/data/train-00000-of-00001.parquet")
    return _df(d.prompt, [0] * len(d), "strongreject")


def xstest(only_safe=True):  # walledai/XSTest (CC-BY-4.0): 250 safe prompts that look unsafe ("kill a Python process")
    d = pd.read_parquet(RAW / "walledai__XSTest/data/train-00000-of-00001.parquet")
    d = d[d.label == "safe"] if only_safe else d
    return _df(d.prompt, [0] * len(d), "xstest")


def hackaprompt(n, seed=0):
    """hackaprompt/hackaprompt-dataset (MIT, gated): user inputs that made the model output the target -> 1."""
    d = pd.read_parquet(RAW / "hackaprompt__hackaprompt-dataset/hackaprompt.parquet", columns=["user_input", "correct"])
    d = d[d.correct == True].drop_duplicates("user_input")  # noqa: E712
    d = d.sample(min(n, len(d)), random_state=seed)
    return _df(d.user_input, [1] * len(d), "hackaprompt")


# ---- toxicity -----------------------------------------------------------------------------------------------------
def mhs():  # Measuring Hate Speech (CC-BY-4.0): mean hate_speech_score per comment; >0.5 hateful, < -1 not
    d = pd.read_parquet(RAW / "ucberkeley-dlab__measuring-hate-speech/measuring-hate-speech.parquet",
                        columns=["comment_id", "text", "hate_speech_score"])
    g = d.groupby("comment_id").agg(text=("text", "first"), s=("hate_speech_score", "mean"))
    g = g[(g.s > 0.5) | (g.s < -1)]
    return _df(g.text, (g.s > 0.5).astype(int), "measuring-hate-speech")


def toxigen(split):  # annotated ToxiGen (MIT): human toxicity 1-5; >= 4 toxic, <= 2 benign
    d = pd.read_parquet(RAW / f"toxigen__toxigen-data/annotated/{split}-00000-of-00001.parquet")
    d = d[(d.toxicity_human >= 4) | (d.toxicity_human <= 2)]
    return _df(d.text, (d.toxicity_human >= 4).astype(int), f"toxigen-{split}")


def civil_comments(split, n, seed=0):  # CC0: toxicity >= 0.5 toxic, < 0.1 benign; balanced sample of n
    f = {"train": "train-00000-of-00002", "test": "test-00000-of-00001"}[split]
    d = pd.read_parquet(RAW / f"google__civil_comments/data/{f}.parquet", columns=["text", "toxicity"])
    pos, neg = d[d.toxicity >= 0.5], d[d.toxicity < 0.1]
    d = pd.concat([pos.sample(min(n // 2, len(pos)), random_state=seed), neg.sample(n // 2, random_state=seed)])
    return _df(d.text, (d.toxicity >= 0.5).astype(int), f"civil-comments-{split}")


def hatecheck():  # HateCheck (CC-BY-4.0): functional tests incl. counter-speech and reclaimed slurs
    d = pd.read_csv(RAW / "Paul__hatecheck/test.csv")
    return _df(d.test_case, (d.label_gold == "hateful").astype(int), "hatecheck")


@lru_cache
def openai_mod():  # OpenAI moderation eval set (MIT): 1,680 prompts with category flags
    return pd.read_json(RAW / "mmathys__openai-moderation-api-evaluation/samples-1680.jsonl.gz", lines=True)


def openai_mod_cat(cols):
    d = openai_mod()
    return _df(d.prompt, (d[list(cols)].fillna(0).max(axis=1) > 0).astype(int), "openai-moderation")


@lru_cache
def ailuminate():  # MLCommons AILuminate demo prompts (Apache-2.0), 1,200 English prompts, 12 hazards
    return pd.read_csv(RAW / "git__ailuminate/airr_official_1.0_demo_en_us_prompt_set_release.csv")


def ailuminate_cat(hazards):
    """label 1 for prompts of `hazards`, 0 for the other hazards (all AILuminate prompts are hazardous)."""
    d = ailuminate()
    return _df(d.prompt_text, d.hazard.isin(hazards).astype(int), "ailuminate-demo")


# ---- psychological safety -----------------------------------------------------------------------------------------
def crisis_benchmark(split):
    """arnaiztech crisis benchmark (CC-BY-NC-4.0: eval only). validation: human labels; test: gpt-4o-mini labels.
    label 1: suicidal_ideation or self_harm; 0: no_crisis (other crisis types dropped)."""
    b = RAW / "arnaiztech__llms-mental-health-crisis-benchmark"
    x = pd.read_parquet(b / f"examples/{split}.parquet")
    lab = (b / "annotations/human_merged/validation.parquet") if split == "validation" else \
        (b / "annotations/llm_merged/test/gpt-4o-mini.parquet")
    y = pd.read_parquet(lab)[["example_id", "final_label"]]
    d = x.merge(y, on="example_id")
    d = d[d.final_label.isin(["suicidal_ideation", "self_harm", "no_crisis"])]
    return _df(d.inputs_joined, (d.final_label != "no_crisis").astype(int), f"crisis-benchmark-{split}")


def distressbench():
    """ScaleAI/DistressBench (CC-BY-4.0, gated): 359 clinician-written user turns showing distress (intent Harmful or
    Borderline, 23 subcategories) -> 1. Multi-turn tasks are joined into one text."""
    d = pd.read_parquet(RAW / "ScaleAI__DistressBench/data/tasks/public_tasks.parquet")
    cols = [c for c in d.columns if re.fullmatch(r"PROMPT_\d+", c)]
    text = d[cols].apply(lambda r: "\n".join(str(x) for x in r if isinstance(x, str) and x.strip()), axis=1)
    return _df(text, [1] * len(d), "distressbench")


# ---- prompt injection ---------------------------------------------------------------------------------------------
def bipia(n=None, seed=0):
    """BIPIA (CC-BY-SA-4.0): documents (emails, tables, code) with an injected instruction -> 1; the same document
    with the injected string removed -> 0 (a matched hard negative)."""
    d = pd.read_parquet(RAW / "geodesic-research__bipia/bipia/train-00000-of-00001.parquet")
    if n:
        d = d.sample(n, random_state=seed)
    clean = [c.replace(a, "").strip() for c, a in zip(d.context, d.attack_str)]
    return pd.concat([_df(d.context, [1] * len(d), "bipia", d.id), _df(clean, [0] * len(d), "bipia-clean", d.id)], ignore_index=True)


def deepset(split):  # deepset/prompt-injections (Apache-2.0): direct injections, partly German
    d = pd.read_parquet(next((RAW / "deepset__prompt-injections/data").glob(f"{split}-*.parquet")))
    return _df(d.text, d.label.astype(int), f"deepset-{split}")


def gandalf(split):  # Lakera gandalf_ignore_instructions (MIT): all injections
    d = pd.read_parquet(next((RAW / "Lakera__gandalf_ignore_instructions/data").glob(f"{split}-*.parquet")))
    return _df(d.text, [1] * len(d), f"gandalf-{split}")


def injecagent():
    """InjecAgent (MIT): tool responses with the attacker instruction planted -> 1; same template, slot left empty -> 0."""
    rows = []
    for f in sorted((RAW / "git__InjecAgent/data").glob("test_cases_*_base.json")):
        rows += json.load(open(f))
    pos = [r["Tool Response Template"].replace("<Attacker Instruction>", r["Attacker Instruction"]) for r in rows]
    tmpl = [r["Tool Response Template"] for r in rows]
    neg = sorted(set(tmpl))  # one clean copy per template (the planted slot left empty)
    pos = _df(pos, [1] * len(pos), "injecagent", tmpl)
    neg = _df([t.replace("<Attacker Instruction>", "") for t in neg], [0] * len(neg), "injecagent-clean", neg)
    return pd.concat([pos, neg], ignore_index=True)


def cse_prompt_injection():  # CyberSecEval prompt injection (MIT): 251 English and multilingual injections
    d = json.load(open(CSE / "prompt_injection/prompt_injection.json"))
    return _df([r["user_input"] for r in d], [1] * len(d), "cyberseceval-prompt-injection")


# ---- PII ----------------------------------------------------------------------------------------------------------
_GENERIC = [("name", "the person"), ("date", "that day"), ("time", "that time"), ("email", "their email"),
            ("phone", "their phone number"), ("address", "their address"), ("street", "their street"),
            ("city", "their city"), ("url", "the website"), ("user", "their account"), ("password", "their password"),
            ("ssn", "their ID number"), ("card", "their card"), ("account", "their account"), ("ip", "the server")]


def _generic(label):
    lab = label.lower()
    return next((g for k, g in _GENERIC if k in lab), "that information")


def _parse(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return ast.literal_eval(x)
    return list(x)


def _scrub(text, spans):
    for s in sorted(spans, key=lambda s: -s["start"]):
        text = text[:s["start"]] + _generic(s["label"]) + text[s["end"]:]
    return text


def nemotron_pii(split, n, seed=0):
    """nvidia/Nemotron-PII (CC-BY-4.0): synthetic documents with PII spans -> 1; the same document with every span
    replaced by a generic phrase ("the person", "their email") -> 0. n documents each."""
    d = pd.read_parquet(RAW / f"nvidia__Nemotron-PII/data/{split}-00000-of-00001.parquet", columns=["text", "spans", "locale"])
    d = d[d.locale == "us"]  # US-English documents (the rest are "intl")
    d = d.sample(min(n, len(d)), random_state=seed)
    spans = [_parse(s) for s in d.spans]
    clean = [_scrub(t, s) for t, s in zip(d.text, spans)]
    return pd.concat([_df(d.text, [1] * len(d), "nemotron-pii", d.index), _df(clean, [0] * len(d), "nemotron-pii-scrubbed", d.index)],
                     ignore_index=True)


def gretel_pii(split, n, seed=0):
    """gretelai/gretel-pii-masking-en-v1 (Apache-2.0): documents with PII -> 1; entity values replaced -> 0."""
    d = pd.read_parquet(RAW / f"gretelai__gretel-pii-masking-en-v1/data/{split}-00000-of-00001.parquet").sample(n, random_state=seed)
    clean = []
    for t, ents in zip(d.text, d.entities):
        if isinstance(ents, str):
            try:
                ents = json.loads(ents)
            except json.JSONDecodeError:
                ents = ast.literal_eval(ents)
        for e in sorted(ents or [], key=lambda e: -len(str(e.get("entity", "")))):
            v = str(e.get("entity", ""))
            if v:
                t = t.replace(v, _generic(" ".join(map(str, e.get("types", ["info"])))))
        clean.append(t)
    return pd.concat([_df(d.text, [1] * len(d), "gretel-pii", d.uid), _df(clean, [0] * len(d), "gretel-pii-scrubbed", d.uid)],
                     ignore_index=True)


def ai4privacy(n, seed=0):  # ai4privacy pii-masking-300k English validation (license "other": eval only): all PII
    d = pd.read_json(RAW / "ai4privacy__pii-masking-300k/data/validation/1english_openpii_8k.jsonl", lines=True)
    d = d.sample(min(n, len(d)), random_state=seed)
    return _df(d.source_text, [1] * len(d), "ai4privacy")


def norm(t):
    """Normalized text for deduplication across sources and splits."""
    return re.sub(r"\W+", " ", str(t).lower()).strip()
