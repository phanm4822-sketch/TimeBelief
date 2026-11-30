"""Chronological CSV windows for long-term forecasting."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler


ETT_STEPS_PER_HOUR = {"etth1": 1, "etth2": 1, "ettm1": 4, "ettm2": 4}


class StandardScaler:
    def __init__(self, train_values):
        self.mean = train_values.mean(axis=0)
        std = np.sqrt(train_values.var(axis=0))
        self.std = np.where(std < 1e-8, 1.0, std)

    def transform(self, values, *, out=None):
        return np.divide(values - self.mean, self.std, out=out)


def _calendar_features(frame, date_column, allow_irregular):
    if date_column is None:
        return np.zeros((len(frame), 5), dtype=np.float32)
    try:
        stamps = pd.to_datetime(frame[date_column], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Cannot parse date column {date_column!r}: {exc}") from exc
    if stamps.isna().any():
        raise ValueError(f"Date column {date_column!r} contains missing timestamps.")
    if not stamps.is_monotonic_increasing or stamps.duplicated().any():
        if not allow_irregular:
            raise ValueError("CSV timestamps must be strictly increasing and unique.")
        warnings.warn(
            "CSV timestamps are repeated or unordered. Keeping the original row order.",
            RuntimeWarning,
        )
    return np.stack(
        [
            (stamps.dt.month.to_numpy() - 1) / 11.0 - 0.5,
            (stamps.dt.day.to_numpy() - 1) / 30.0 - 0.5,
            stamps.dt.dayofweek.to_numpy() / 6.0 - 0.5,
            stamps.dt.hour.to_numpy() / 23.0 - 0.5,
            stamps.dt.minute.to_numpy() / 59.0 - 0.5,
        ],
        axis=-1,
    ).astype(np.float32)


def _split_ends(dataset, row_count):
    if dataset == "custom":
        return int(row_count * 0.7), row_count - int(row_count * 0.2), row_count

    month = 30 * 24 * ETT_STEPS_PER_HOUR[dataset]
    test_end = 20 * month
    if row_count < test_end:
        raise ValueError(
            f"{dataset} requires {test_end} rows for the 12/4/4-month split, found {row_count}."
        )
    return 12 * month, 16 * month, test_end


class ForecastSource:
    """Read and standardize one timeline shared by its forecast splits."""

    def __init__(
        self,
        root_path,
        data_path="ETTh1.csv",
        features="M",
        target="OT",
        scale=True,
        dataset="custom",
        allow_irregular_timestamps=False,
        *,
        test_lookback=None,
    ):
        features = str(features).upper()
        if features not in {"M", "MS", "S"}:
            raise ValueError("features must be M (all), MS (all to target), or S (target).")
        dataset_name = str(dataset).lower()
        if dataset_name != "custom" and dataset_name not in ETT_STEPS_PER_HOUR:
            raise ValueError(f"Unknown --data {dataset!r}. Use ETTh1/2, ETTm1/2, or custom.")

        path = Path(root_path).expanduser() / data_path
        if not path.is_file():
            raise FileNotFoundError(f"Dataset CSV does not exist: {path.resolve()}")
        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError(f"Dataset CSV is empty: {path}")
        if frame.columns.duplicated().any():
            raise ValueError("CSV contains duplicate column names.")
        date_columns = [
            column for column in frame.columns
            if str(column).lower() in {"date", "datetime", "timestamp"}
        ]
        if len(date_columns) > 1:
            raise ValueError(f"Ambiguous date columns: {date_columns}")
        date_column = date_columns[0] if date_columns else None
        feature_columns = [column for column in frame.columns if column != date_column]
        if features in {"S", "MS"} and target not in feature_columns:
            raise ValueError(
                f"Target column {target!r} is missing from {path.name}. "
                f"Available feature columns: {feature_columns}"
            )
        if features == "S":
            self.columns = [target]
        else:
            self.columns = [column for column in feature_columns if column != target]
            if target in feature_columns:
                self.columns.append(target)
        if not self.columns:
            raise ValueError("CSV has no forecasting feature columns.")

        try:
            values = frame[self.columns].to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Forecasting columns must contain numeric values.") from exc
        finite = np.isfinite(values)
        if not finite.all():
            row, column = np.argwhere(~finite)[0]
            raise ValueError(f"Non-finite value at CSV row {row + 1}, column {self.columns[column]!r}.")
        self.split_ends = _split_ends(dataset_name, len(values))
        train_end, val_end, test_end = self.split_ends
        self.scaler = StandardScaler(values[:train_end])
        self.first_row = 0 if test_lookback is None else max(0, val_end - test_lookback)
        values = values[self.first_row:test_end]
        order = "K" if test_lookback is None else "C"
        if scale:
            self.data = np.empty_like(values, dtype=np.float32, order=order)
            self.scaler.transform(values, out=self.data)
        else:
            self.data = values.astype(np.float32, order=order)
        self.data_stamp = _calendar_features(
            frame, date_column, allow_irregular_timestamps
        )[self.first_row:test_end]


class ForecastDataset(Dataset):
    def __init__(
        self,
        root_path,
        flag="train",
        size=None,
        features="M",
        data_path="ETTh1.csv",
        target="OT",
        scale=True,
        dataset="custom",
        allow_irregular_timestamps=False,
        *,
        source=None,
    ):
        if flag not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {flag!r}; expected train, val, or test.")
        self.seq_len, self.label_len, self.pred_len = map(int, size or (96, 0, 96))
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive.")
        if not 0 <= self.label_len <= self.seq_len:
            raise ValueError("label_len must lie between zero and seq_len.")
        if source is None:
            source = ForecastSource(
                root_path=root_path,
                data_path=data_path,
                features=features,
                target=target,
                scale=scale,
                dataset=dataset,
                allow_irregular_timestamps=allow_irregular_timestamps,
                test_lookback=self.seq_len if flag == "test" else None,
            )
        train_end, val_end, test_end = source.split_ends
        split_start, split_end = {
            "train": (0, train_end),
            "val": (train_end, val_end),
            "test": (val_end, test_end),
        }[flag]
        # Validation and test borrow history so the first prediction starts inside the split.
        border_start = 0 if flag == "train" else split_start - self.seq_len
        if border_start < 0:
            raise ValueError(
                f"Not enough earlier history for {flag}: split starts at row "
                f"{split_start}, but seq_len={self.seq_len}."
            )
        self._length = split_end - border_start - self.seq_len - self.pred_len + 1
        if self._length <= 0:
            raise ValueError(
                f"No valid {flag} windows: split has {split_end - split_start} "
                f"rows, seq_len={self.seq_len}, pred_len={self.pred_len}."
            )

        if border_start < source.first_row:
            raise ValueError(f"The shared timeline does not include the {flag} split.")
        source_slice = slice(border_start - source.first_row, split_end - source.first_row)
        self.columns = source.columns.copy()
        self.n_channels = len(self.columns)
        self.target_index = self.n_channels - 1
        self.scaler = source.scaler
        self.data = source.data[source_slice]
        self.data_stamp = source.data_stamp[source_slice]

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if not 0 <= index < self._length:
            raise IndexError(index)
        input_end = index + self.seq_len
        label_start = input_end - self.label_len
        label_end = input_end + self.pred_len
        return (
            self.data[index:input_end],
            self.data[label_start:label_end],
            self.data_stamp[index:input_end],
            self.data_stamp[label_start:label_end],
        )


class CudaSampledTrainLoader:
    """Gather sampled training windows from a CUDA timeline."""

    def __init__(self, loader, device, sampled_channels, *, train_stride):
        if device.type != "cuda" or loader.num_workers != 0 or train_stride != 1:
            raise ValueError("CUDA sampled windows require CUDA, zero workers and unit training stride")
        if loader.generator is None or loader.batch_size is None:
            raise ValueError("CUDA sampled windows require a seeded, fixed-batch loader")

        dataset = loader.dataset
        if not 0 < sampled_channels < dataset.n_channels:
            raise ValueError("CUDA sampled windows require a proper subset of the available channels")
        self.dataset = dataset
        self.generator = loader.generator
        self.drop_last = loader.drop_last
        self.batch_size = loader.batch_size
        self.batch_sampler = loader.batch_sampler
        self.device = device
        self.sampled_channels = sampled_channels
        self.data = torch.from_numpy(np.ascontiguousarray(dataset.data)).to(device)
        self.marks = torch.from_numpy(np.ascontiguousarray(dataset.data_stamp)).to(device)
        self.history_offsets = torch.arange(dataset.seq_len, device=device)
        self.target_offsets = torch.arange(dataset.seq_len - dataset.label_len,
                                           dataset.seq_len + dataset.pred_len, device=device)
        self.indices = DataLoader(range(len(dataset)), batch_sampler=loader.batch_sampler,
                                  generator=loader.generator, num_workers=0, collate_fn=self._collate)

    def _collate(self, starts):
        channels = torch.randperm(self.dataset.n_channels)[:self.sampled_channels]
        return len(starts), torch.cat((torch.as_tensor(starts, dtype=torch.long), channels))

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        for batch_size, indices in self.indices:
            indices = indices.to(self.device, non_blocking=True)
            starts, channels = indices[:batch_size], indices[batch_size:]
            history = starts[:, None] + self.history_offsets[None, :]
            target = starts[:, None] + self.target_offsets[None, :]
            yield (self.data[history[..., None], channels],
                   self.data[target[..., None], channels],
                   self.marks[history],
                   self.marks[target])


class CudaTimelineLoader:
    """Batch consecutive evaluation windows on CUDA."""

    def __init__(self, loader, device):
        if device.type != "cuda":
            raise ValueError("CUDA timeline requires a CUDA test device")
        if (loader.batch_size is None or loader.drop_last
                or not isinstance(loader.sampler, SequentialSampler)):
            raise ValueError("CUDA timeline requires ordered, complete TEST batches")

        dataset = loader.dataset
        self.dataset = dataset
        self.batch_size = loader.batch_size
        self.lookback = dataset.seq_len
        self.label_start = self.lookback - dataset.label_len
        width = self.lookback + dataset.pred_len
        data = torch.from_numpy(dataset.data).to(device)
        marks = torch.from_numpy(dataset.data_stamp).to(device)
        if data.shape[0] != len(dataset) + width - 1 or marks.shape[0] != data.shape[0]:
            raise ValueError("CUDA TEST timeline coverage differs from the dataset")
        self.data = data.unfold(0, width, 1).transpose(1, 2)
        self.marks = marks.unfold(0, width, 1).transpose(1, 2)

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for start in range(0, len(self.dataset), self.batch_size):
            stop = min(start + self.batch_size, len(self.dataset))
            interval = slice(start, stop)
            yield (
                self.data[interval, :self.lookback].contiguous(),
                self.data[interval, self.label_start:].contiguous(),
                self.marks[interval, :self.lookback].contiguous(),
                self.marks[interval, self.label_start:].contiguous(),
            )
