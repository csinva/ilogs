---
title: Python
---

# Python API

```python
import ilogs

blob = ilogs.compress(b"...")                 # bytes or str in, archive bytes out
data = ilogs.decompress(blob)                 # the original bytes, exactly
ilogs.compress_file("app.log")                # app.log.ilog (streams; any size)
ilogs.decompress_file("app.log.ilog")         # app.log
```

The first call loads the model onto the GPU; later calls in the same process reuse it. A process holds one model at a
time, so alternating between `"default"` and `"long"` reloads it.

## In memory

{{api:compress}}
{{api:decompress}}

## Files

{{api:compress_file}}
{{api:decompress_file}}

## Inspect and check

{{api:info}}
{{api:doctor}}

## Errors

{{api:FormatError}}
{{api:CoderMismatch}}

Missing files and existing outputs raise the usual `FileNotFoundError` and `FileExistsError`.

## Constants

{{api:DEFAULT_CODER}}

## Recipes

<details><summary>A progress bar with tqdm</summary>

```python
from tqdm import tqdm
import ilogs, os

src = "big.log"
with tqdm(total=os.path.getsize(src), unit="B", unit_scale=True) as bar:
    ilogs.compress_file(src, progress=lambda done, total: bar.update(done - bar.n))
```
</details>

<details><summary>Many files in one process</summary>

The model loads once per process, so loop in one process rather than calling the CLI per file:

```python
import glob, ilogs
for f in glob.glob("logs/*.log"):
    ilogs.compress_file(f, verify=True)
```
</details>

<details><summary>Several processes on one GPU</summary>

Use the `spawn` start method (or import and call ilogs only inside the workers): CUDA cannot be shared across `fork`, and
ilogs raises an error if a model loaded in the parent is used in a forked child.

Each process needs 12 GB of free GPU memory when it starts, then takes part of the free memory for its KV cache. To fit
more processes, cap each one with `ILOGS_GPU_GB` before importing ilogs; the archives do not change:

```python
import os
os.environ["ILOGS_GPU_GB"] = "8"
import ilogs
```
</details>

<details><summary>Check archives without a GPU</summary>

```python
import glob, ilogs
for f in glob.glob("*.ilog"):
    i = ilogs.info(f)
    print(f, ilogs.api.coder_label(i["coder"]), i["raw_bytes"], "->", i["archive_bytes"], "ratio", i["ratio"])
```
</details>

<details><summary>Handle bad archives</summary>

```python
try:
    data = ilogs.decompress(blob)
except ilogs.FormatError:
    ...   # not an archive, or truncated / corrupted
except ilogs.CoderMismatch:
    ...   # written with other weights: install the version that wrote it
```
</details>
