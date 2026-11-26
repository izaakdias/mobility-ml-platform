# 0004: Keep LightGBM and multi-threaded PyTorch in separate processes

**Status:** accepted

## Context
Both libraries link their own OpenMP runtime. On macOS (Apple silicon) we observed, with minimal
reproductions:

| Order in one process | Result |
|---|---|
| import torch → train LightGBM | segfault (exit 139) |
| import LightGBM → torch forward/backward, default threads | deadlock: 0% CPU, never returns |
| import LightGBM → torch with `set_num_threads(1)` | works |

The first full training run hung for 10+ minutes before this was understood.

## Decision
* `train-eta` trains LightGBM in the main process and the Transformer in a child process
  (`python -m mobility.training.torch_worker`) that never imports LightGBM.
* `ablation` only imports torch, so it keeps every core.
* Processes that genuinely need both (the API, the test suite) import LightGBM first, and
  `mobility.runtime.configure_torch()` switches torch to one thread. One thread is also the right
  setting for single-request inference latency.

## Consequences
* Training data for the Transformer is handed over as Parquet files in `artifacts/tmp/`.
* Linux containers are less affected (both usually use `libgomp`), but the same rules apply there
  so behaviour is identical everywhere.
