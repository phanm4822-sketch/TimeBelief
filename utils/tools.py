"""Random seeds, experiment output, and forecasting metrics."""

from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch


def seed_everything(seed, deterministic=False):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic)


@contextmanager
def _atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        draft = Path(handle.name)
    try:
        yield draft
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def atomic_json_save(value, path):
    with _atomic_output(path) as draft:
        draft.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def atomic_torch_save(value, path, *, replica=None):
    """Serialize once and atomically publish one or two independent files."""
    with ExitStack() as stack:
        replica_draft = stack.enter_context(_atomic_output(replica)) if replica is not None else None
        draft = stack.enter_context(_atomic_output(path))
        torch.save(value, draft)
        if replica_draft is not None:
            shutil.copyfile(draft, replica_draft)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model", "args", "columns", "scaler", "horizons",
                "epoch", "best_epoch", "best_score", "best_val", "optimizer",
                "scheduler", "grad_scaler", "rng", "bad_epochs"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"Invalid TimeBelief checkpoint: {path}")
    return checkpoint


class StreamingMetrics:
    """Accumulate element-weighted FP64 errors on the evaluation device."""

    def __init__(self):
        self.totals = None
        self.count = 0

    def update(self, prediction, target):
        prediction, target = prediction.detach(), target.detach()
        if prediction.shape == target.shape and target.is_floating_point():
            error = prediction.to(dtype=torch.float64, copy=True)
            error.sub_(target)
        else:
            error = prediction.double() - target.double()
        if not error.numel():
            return
        error.abs_()
        invalid = ~torch.isfinite(error.amax())
        absolute_error = error.sum()
        squared_error = error.square_().sum()
        batch_totals = torch.stack((squared_error, absolute_error, invalid))
        if self.totals is None:
            self.totals = batch_totals
        else:
            self.totals.add_(batch_totals)
        self.count += error.numel()

    def compute(self):
        if not self.count:
            raise ValueError("Evaluation loader contains no prediction elements")
        squared_error, absolute_error, invalid_batches = self.totals.tolist()
        if invalid_batches:
            raise FloatingPointError("Non-finite prediction or target during evaluation")
        mse = squared_error / self.count
        return {"mse": mse, "mae": absolute_error / self.count,
                "rmse": math.sqrt(mse), "elements": self.count}

