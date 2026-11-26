"""OpenMP coexistence rules for LightGBM + PyTorch (see docs/decisions/0004-openmp-runtimes.md).

LightGBM and PyTorch each link their own OpenMP runtime. On macOS:
  * torch imported first, then LightGBM trains   -> segfault
  * LightGBM imported first, torch multi-threaded -> deadlock (0% CPU forever)
  * LightGBM imported first, torch single-threaded -> fine

So: processes that need both (API, tests) import LightGBM first and run torch with one
thread, which is also what you want for single-request inference latency. Heavy
Transformer training runs in its own process that never imports LightGBM.
"""

from __future__ import annotations

import sys


def configure_torch() -> None:
    import torch

    if "lightgbm" in sys.modules:
        torch.set_num_threads(1)
