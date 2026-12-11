"""mycoai_compat.py -- the workarounds the released MycoAI package needs, in one place.

Import this module BEFORE importing mycoai.

1. mycoai/__init__.py calls wandb.login() at import, which fails without credentials
   (manuscript Appendix A). We stub it and put wandb in disabled mode.
2. PyTorch >= 2.6 refuses to unpickle MycoAI checkpoints by default (Appendix A).
   load_trusted() passes weights_only=False; use it only on files you trust.
3. MycoAI's trainer opens a wandb run and, after the last epoch, queries the wandb
   API. Offline that raises before the model is returned. patch_trainer() swaps in an
   in-memory run, so training never touches wandb and the per-epoch metrics are kept.
4. See below: NumPy 2 aliases that wandb 0.15 needs at import.
"""
import os
import time
import warnings

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

# 4. wandb 0.15 (the version mycoai-its pins) uses np.float_ and np.complex_, which NumPy 2
#    removed, so with NumPy 2 in the env `import wandb` fails. Restore the old aliases
#    (nothing changes under NumPy 1, where they still exist).
import numpy as _np  # noqa: E402

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for _old, _new in (("float_", "float64"), ("complex_", "complex128"), ("string_", "bytes_"),
                       ("unicode_", "str_"), ("cfloat", "complex128"), ("singlecomplex", "complex64"),
                       ("longfloat", "longdouble"), ("clongfloat", "clongdouble"),
                       ("longcomplex", "clongdouble"), ("bool8", "bool_"), ("int0", "intp"),
                       ("uint0", "uintp"), ("object0", "object_"), ("str0", "str_"),
                       ("bytes0", "bytes_"), ("void0", "void"), ("NaN", "nan"), ("Inf", "inf"),
                       ("PINF", "inf"), ("infty", "inf"), ("Infinity", "inf")):
        try:
            getattr(_np, _old)
        except AttributeError:
            setattr(_np, _old, getattr(_np, _new))
    if not hasattr(_np, "NINF"):
        _np.NINF = -_np.inf

import wandb  # noqa: E402

wandb.login = lambda *a, **k: True

import torch  # noqa: E402

_torch_load = torch.load


def load_trusted(path, map_location=None):
    """Load a pickled MycoAI SeqClassNetwork. Only for checkpoints you trust."""
    return _torch_load(path, map_location=map_location, weights_only=False)


class _Config(dict):
    def update(self, *a, **k):
        try:
            super().update(*a, **k)
        except Exception:
            pass


class OfflineRun:
    """Stands in for a wandb run and keeps the per-epoch log in memory."""

    project = "offline"
    _run_id = "local"

    def __init__(self):
        self.config = _Config()
        self.history = []

    def watch(self, *a, **k):
        pass

    def unwatch(self, *a, **k):
        pass

    def log(self, metrics, *a, **k):
        row = {}
        for key, val in metrics.items():
            try:
                row[key] = float(val)
            except Exception:
                row[key] = str(val)
        row["_time"] = time.time()
        self.history.append(row)

    def finish(self, *a, **k):
        pass


class _OfflineApi:
    def __init__(self, *a, **k):
        pass

    def run(self, *a, **k):
        raise wandb.CommError("offline: no wandb API")


def patch_trainer():
    """Route SeqClassTrainer's wandb calls to an OfflineRun and return that run."""
    from mycoai.train import SeqClassTrainer

    run = OfflineRun()
    SeqClassTrainer.wandb_init = staticmethod(lambda *a, **k: run)
    wandb.Api = _OfflineApi
    return run
