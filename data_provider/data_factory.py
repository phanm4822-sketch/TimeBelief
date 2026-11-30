"""Build training and evaluation data loaders."""

import random
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, default_collate

from .data_loader import ForecastDataset, ForecastSource


def _seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


class _PackedTestDataset(ForecastDataset):
    """Materialize consecutive test windows without per-sample collation."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data = np.ascontiguousarray(self.data)
        self.data_stamp = np.ascontiguousarray(self.data_stamp)

    def __getitems__(self, indices):
        start = indices[0]
        stop = start + len(indices)
        if start < 0 or stop > len(self) or any(index != start + offset for offset, index in enumerate(indices)):
            return default_collate([self[index] for index in indices])

        lookback = self.seq_len
        width = lookback + self.pred_len
        label_start = lookback - self.label_len
        source_stop = stop + width - 1
        data = np.lib.stride_tricks.sliding_window_view(self.data[start:source_stop], width, axis=0)
        stamps = np.lib.stride_tricks.sliding_window_view(self.data_stamp[start:source_stop], width, axis=0)
        windows = (data[:, :, :lookback], data[:, :, label_start:],
                   stamps[:, :, :lookback], stamps[:, :, label_start:])
        return [torch.from_numpy(window.transpose(0, 2, 1).copy(order="C")) for window in windows]


class _PackedSampledTrainingDataset(ForecastDataset):
    """Batch shuffled windows with shared channel sampling."""

    def __init__(self, *, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        width = self.seq_len + self.pred_len
        self._windows = np.lib.stride_tricks.sliding_window_view(self.data, width, axis=0)
        self._marks = np.lib.stride_tricks.sliding_window_view(self.data_stamp, width, axis=0)

    def __getitems__(self, indices):
        starts = np.asarray(indices)
        selected = torch.randperm(self.n_channels)[:self.channels].numpy()
        values = self._windows[starts[:, None], selected[None, :]].transpose(0, 2, 1)
        marks = self._marks[starts].transpose(0, 2, 1)
        label_start = self.seq_len - self.label_len
        return [torch.from_numpy(np.ascontiguousarray(array)) for array in
                (values[:, :self.seq_len], values[:, label_start:],
                 marks[:, :self.seq_len], marks[:, label_start:])]


def _identity_collate(batch):
    return batch


def _sample_channel_collate(batch, channels):
    """Sample channels before materializing the batch tensors."""
    count = batch[0][0].shape[-1]
    if channels >= count:
        return default_collate(batch)
    selected = torch.randperm(count)[:channels].numpy()
    compact = [
        (np.ascontiguousarray(x[:, selected]), np.ascontiguousarray(y[:, selected]), x_mark, y_mark)
        for x, y, x_mark, y_mark in batch
    ]
    return default_collate(compact)


def _source_options(args):
    return dict(
        root_path=args.root_path,
        data_path=args.data_path,
        features=args.features,
        target=args.target,
        scale=getattr(args, "scale", True),
        dataset=args.data,
        allow_irregular_timestamps=getattr(args, "allow_irregular_timestamps", False),
    )


def load_data_source(args, *, test_only=False):
    """Load the timeline for training or standalone evaluation."""
    test_lookback = args.seq_len if test_only else None
    return ForecastSource(**_source_options(args), test_lookback=test_lookback)


def data_provider(args, flag, horizon=None, *, source=None):
    """Use the longest requested horizon unless an explicit horizon is given."""
    pred_len = horizon if horizon is not None else args.pred_len
    workers = int(getattr(args, "num_workers", 0))
    if workers < 0:
        raise ValueError("num_workers cannot be negative.")
    training = flag == "train"
    stride_option = "train_stride" if training else "val_stride"
    sample_stride = 1 if flag == "test" else int(getattr(args, stride_option, 1))
    if sample_stride < 1:
        raise ValueError("Window stride must be positive.")
    eval_batch_size = int(getattr(args, "eval_batch_size", 0))
    batch_size = eval_batch_size if not training and eval_batch_size > 0 else int(args.batch_size)
    sampled_channels = int(getattr(args, "train_channel_sample", 0)) if training else 0
    if sampled_channels and str(args.features).upper() != "M":
        raise ValueError("Training channel sampling requires features=M.")
    options = _source_options(args)
    pack_train = sampled_channels > 0 and workers == 0 and sample_stride == 1
    if pack_train and source is None:
        source = ForecastSource(**options)
    kwargs = dict(flag=flag, size=(args.seq_len, args.label_len, pred_len), source=source, **options)
    if flag == "test":
        dataset = _PackedTestDataset(**kwargs)
        collate = _identity_collate
    elif pack_train and sampled_channels < len(source.columns):
        dataset = _PackedSampledTrainingDataset(channels=sampled_channels, **kwargs)
        collate = _identity_collate
    else:
        dataset = ForecastDataset(**kwargs)
        collate = partial(_sample_channel_collate, channels=sampled_channels) if sampled_channels else None
    loader_dataset = dataset
    if sample_stride > 1:
        loader_dataset = Subset(dataset, range(0, len(dataset), sample_stride))
    pin_memory = (
        bool(getattr(args, "pin_memory", False))
        and bool(getattr(args, "use_gpu", True))
        and torch.cuda.is_available()
    )
    loader = DataLoader(
        loader_dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=workers,
        drop_last=training and bool(getattr(args, "drop_last_train", False)),
        pin_memory=pin_memory,
        persistent_workers=workers > 0 and bool(getattr(args, "persistent_workers", False)),
        worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(int(getattr(args, "seed", 2026))),
        collate_fn=collate,
    )
    return dataset, loader
