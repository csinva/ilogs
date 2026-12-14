---
title: Guide
---

# ilogs

ilogs compresses text and logs losslessly with a small language model on one NVIDIA GPU. The model predicts each next
token and an arithmetic coder spends few bits on the likely ones, so predictable text such as agent traces and system logs
shrinks far more than with gzip, zstd or xz. Decompression restores the input byte for byte.

<div class="cards">
<a class="card" href="cli.html"><b>Command line</b><span>Compress and restore files like gzip or zstd: <code>ilogs FILE</code>, <code>ilogs -d FILE.ilog</code>.</span></a>
<a class="card" href="python.html"><b>Python</b><span><code>ilogs.compress(data)</code>, <code>ilogs.decompress(blob)</code> and file helpers.</span></a>
</div>

## Install

You need Linux, Python 3.11+ and an NVIDIA GPU with about 12 GB free.

```bash
pip install --pre ilogs   # builds three small C extensions (needs a C compiler)
ilogs --doctor            # checks the machine, downloads the weights, runs the self-test
```

`--pre` is needed while ilogs is a release candidate. To work on ilogs itself, install from a clone instead:
`git clone https://github.com/voyage-ai/ilogs && cd ilogs && pip install -e ".[dev]"`.

The weights download from the Hugging Face Hub on first use (a pinned revision, checked by sha256).
<details><summary>Offline machines</summary>

On a machine that has the weights, write a bundle with `python -m ilogs.bundle` and copy it over, then point
`ILOGS_HOME` at it. ilogs then never downloads anything, and archives are byte-identical either way.
</details>

## Quickstart

```bash
ilogs app.log                 # writes app.log.ilog, keeps app.log
ilogs -d app.log.ilog         # restores app.log byte for byte
ilogs -l app.log.ilog         # model, sizes and ratio (no GPU needed)
```

```python
import ilogs
blob = ilogs.compress(open("app.log", "rb").read())
assert ilogs.decompress(blob) == open("app.log", "rb").read()
```

## Models

{{models}}

An archive records which model wrote it, so decompression always picks the right one. Choose the model only when
compressing.

## How fast, how small

On one H100, the default model compresses 1 GB in about 8 min and decompresses it in about 12 min at a compression ratio
of about 12.7 on agent logs and Wikipedia; the long model reaches about 14.6 at about 7x the time. A 10 MB file takes
about 8 s to compress and 27 s to decompress, counting the model load.

<details><summary>Memory use</summary>

- GPU: about 12 GB free for one process. Several processes can share a GPU (about 8 GB each); `ILOGS_GPU_GB` caps one
  process's share without changing the archive.
- Host: compressing 1 GB uses about 33 GB of RAM, decompressing about 40 GB. Files of any size are processed in frames of
  up to 1 GiB, so memory does not grow beyond that.
</details>

## What gets compressed how

<details><summary>Text, nearly-text and binary input</summary>

- **Text** (UTF-8) is coded by the model.
- **Mostly text** with a few invalid bytes (up to 5%: stray binary, Latin-1, text database files) is also coded by the
  model, with each invalid byte carried as a private-use character.
- **Binary** data (executables, already-compressed files, UTF-16, legacy CJK encodings) and **tiny** inputs go to LZMA2
  (as in xz), which codes them better. Text frames are also tried with LZMA2, and the smaller result is kept.

Every frame stores its length and a CRC32, which decompression checks.
</details>

<details><summary>Why it is safe to delete the originals</summary>

- On first load on each machine, a model must reproduce a known archive exactly (the self-test); otherwise ilogs refuses
  to run.
- `--verify` / `verify=True` decodes each archive before handing it out; `ilogs --rm` always does.
- Archives record the hashes of the weights and tokenizer, so an install with different weights fails at once with
  `CoderMismatch` instead of after a long decode.
- Research flags that would change archive bytes are refused unless `ILOGS_RESEARCH=1`.
</details>

## Environment variables

{{env}}

## Troubleshooting

<details><summary><code>FormatError</code>: not an ilogs archive, or truncated / corrupted</summary>

The file is not an `.ilog` archive, was cut short (an interrupted copy), or was damaged. `ilogs -l FILE` shows whether
the header is readable. Archives written by pre-release ilogs builds are not read by this version.
</details>

<details><summary><code>CoderMismatch</code>: the weights or tokenizer differ</summary>

The archive was written with different weights than the ones installed. `ilogs -l -v FILE` prints the ilogs version and
environment that wrote it; install that version (or its weights bundle) to decompress.
</details>

<details><summary>Out of GPU memory, or several jobs on one GPU</summary>

Each process needs about 8 GB. Set `ILOGS_GPU_GB=8` (or lower) for each process so they fit together. This changes speed,
not the archive.
</details>

<details><summary>Weights do not download</summary>

The Hugging Face cache must be writable (set `HF_HOME` to a writable directory). Behind a firewall, use a bundle (see
*Offline machines* above).
</details>

<details><summary>The self-test or <code>--doctor</code> fails</summary>

Run `ilogs --doctor` and read the failing line: it names the package version, compiler, GPU or weights problem. The
self-test failing means this machine would not reproduce archives exactly, so ilogs will not run there.
</details>
