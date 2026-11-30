"""Training and evaluation for TimeBelief."""

from contextlib import nullcontext
from pathlib import Path
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from data_provider.data_factory import data_provider, load_data_source
from data_provider.data_loader import CudaSampledTrainLoader, CudaTimelineLoader
from exp.forecast import CompiledForecast, CudaGraphForecast
from models.TimeBelief import Model
from utils.tools import StreamingMetrics, atomic_json_save, atomic_torch_save, load_checkpoint, seed_everything


MODEL_OPTIONS = (
    "seq_len", "pred_len", "train_horizons", "patch_len", "stride", "padding_patch",
    "d_model", "n_heads", "d_ff", "e_layers", "ridge", "query_scale", "revin",
    "revin_affine", "subtract_last", "batch_norm", "difference_embedding",
    "readout_norm", "absolute_head", "use_calendar", "stats_absolute", "stat_hidden",
    "belief_q_level", "belief_q_trend", "belief_hidden",
)
DATA_OPTIONS = ("data", "features", "target", "scale", "label_len")
TRAIN_OPTIONS = (
    "seed", "deterministic", "optimizer", "learning_rate", "weight_decay", "schedule",
    "pct_start", "amp", "eval_amp", "batch_size", "eval_batch_size", "train_stride",
    "val_stride", "joint_full_window_val", "drop_last_train", "train_channel_sample",
    "train_affine_scale_std", "train_affine_shift_std", "mae_weight", "selection_metric",
    "checkpoint_ref_mse", "checkpoint_ref_mae", "clip_grad", "min_delta", "dropout",
    "head_dropout", "gradient_checkpointing", "channel_chunk_size",
)


class Exp_Main:
    def __init__(self, args):
        self.args = args
        self._data_source = None
        self.horizons = args.train_horizons or [args.pred_len]
        self.device = torch.device(f"cuda:{args.gpu}" if args.use_gpu else "cpu")
        if args.use_gpu:
            torch.cuda.set_device(self.device)
        seed_everything(args.seed, args.deterministic)
        self.amp = args.amp if args.use_gpu else "none"
        self.horizon_rng = np.random.default_rng(args.seed + 7919)
        self.model = Model(args).float().to(self.device)
        if args.is_training and args.initial_checkpoint:
            checkpoint = load_checkpoint(args.initial_checkpoint)
            self._load_model(checkpoint)
            print(f"Initialized from {args.initial_checkpoint}", flush=True)

    def _autocast(self, eval_precision=None):
        precision = self.amp if self.model.training else eval_precision or self.args.eval_amp or self.amp
        if self.device.type == "cpu" or precision == "none":
            return nullcontext()
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def _get_data(self, split, horizon=None):
        test_only = split == "test" and not self.args.is_training
        if self._data_source is None or (not test_only and self._data_source.first_row):
            self._data_source = load_data_source(self.args, test_only=test_only)
        dataset, loader = data_provider(self.args, split, horizon=horizon, source=self._data_source)
        if not len(loader):
            raise ValueError(f"The {split} split has no forecasting batches")
        channels = self.args.enc_in
        if channels is not None and channels != dataset.n_channels:
            raise ValueError(f"Expected {channels} channels, found {dataset.n_channels} in {split}")
        return dataset, loader

    def _forward(self, batch, dataset, horizon, predictor=None):
        args = self.args
        forecast = slice(args.label_len, args.label_len + horizon)
        history = batch[0].to(self.device, dtype=torch.float32, non_blocking=True)
        target = batch[1][:, forecast].to(self.device, dtype=torch.float32, non_blocking=True)

        scale_std, shift_std = args.train_affine_scale_std, args.train_affine_shift_std
        augment = self.model.training and (scale_std or shift_std)
        if augment:
            shape = (history.size(0), 1, history.size(-1))
            scale = history.new_empty(shape).normal_().mul_(scale_std).exp_() if scale_std else 1.0
            shift = history.new_empty(shape).normal_().mul_(shift_std) if shift_std else 0.0
            history = history * scale + shift

        calendar = {}
        if args.use_calendar:
            calendar = {
                "x_mark": batch[2].to(self.device, dtype=torch.float32, non_blocking=True),
                "future_mark": batch[3][:, forecast].to(self.device, dtype=torch.float32, non_blocking=True),
            }
        predict = self.model if predictor is None else predictor
        prediction = predict(history, horizon=horizon, **calendar)
        if augment:
            prediction = (prediction.float() - shift) / scale
        if args.features == "MS":
            channel = dataset.target_index
            prediction = prediction[..., channel:channel + 1]
            target = target[..., channel:channel + 1]
        if prediction.shape != target.shape:
            raise ValueError(f"Forecast shape {prediction.shape} differs from target {target.shape}")
        return prediction, target

    @torch.no_grad()
    def _evaluate(self, dataset, loader, horizons, output_dir=None, *, predictor=None, eval_precision=None):
        self.model.eval()
        scores = {horizon: StreamingMetrics() for horizon in horizons}
        inverse = {}
        if self.args.inverse_metrics:
            std = dataset.scaler.std if self.args.scale else np.ones(dataset.n_channels)
            if self.args.features == "MS":
                std = std[dataset.target_index:dataset.target_index + 1]
            scale = torch.as_tensor(std, device=self.device, dtype=torch.float64)
            inverse = {horizon: StreamingMetrics() for horizon in horizons}

        arrays = {}
        offset = 0
        try:
            for batch in loader:
                count = batch[0].size(0)
                for horizon in horizons:
                    with self._autocast(eval_precision):
                        prediction, target = self._forward(batch, dataset, horizon, predictor)
                    scores[horizon].update(prediction, target)
                    if inverse:
                        inverse[horizon].update(prediction.double() * scale, target.double() * scale)
                    if output_dir is not None:
                        if horizon not in arrays:
                            suffix = "" if len(horizons) == 1 else f"_h{horizon}"
                            shape = (len(loader.dataset), horizon, prediction.size(-1))
                            arrays[horizon] = []
                            for name in ("pred", "true"):
                                path = output_dir / f"{name}{suffix}.npy"
                                draft = path.with_suffix(".npy.tmp")
                                array = np.lib.format.open_memmap(draft, "w+", dtype=np.float32, shape=shape)
                                arrays[horizon].append((array, draft, path))
                        for (array, _, _), values in zip(arrays[horizon], (prediction, target)):
                            array[offset:offset + count] = values.float().cpu().numpy()
                offset += count
            if offset != len(loader.dataset):
                raise ValueError(f"Expected {len(loader.dataset)} evaluation windows, visited {offset}")
            metrics = {str(horizon): score.compute() for horizon, score in scores.items()}
            for horizon, score in inverse.items():
                metrics[str(horizon)]["inverse"] = score.compute()
            for entries in arrays.values():
                for array, draft, path in entries:
                    array.flush()
                    array._mmap.close()
                    draft.replace(path)
            return metrics
        finally:
            for entries in arrays.values():
                for array, draft, _ in entries:
                    if not array._mmap.closed:
                        array._mmap.close()
                    draft.unlink(missing_ok=True)

    @staticmethod
    def _average(scores, metric):
        return float(np.mean([row[metric] for row in scores.values()]))

    def _make_optimizer(self, batches):
        args = self.args
        optimizer_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[args.optimizer]
        fused = getattr(args, "fused_optimizer", False)
        if fused and self.device.type != "cuda":
            raise ValueError("--fused_optimizer requires a CUDA device")
        options = {"fused": True} if fused else {}
        optimizer = optimizer_cls(self.model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, **options)
        scheduler = None
        if args.schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.train_epochs)
        elif args.schedule == "half_decay":
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5)
        elif args.schedule in {"one_cycle", "delayed_decay"}:
            # Both schedules use OneCycle's initial learning rate and momentum.
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=args.learning_rate, steps_per_epoch=batches,
                epochs=args.train_epochs, pct_start=args.pct_start,
            )
        return optimizer, scheduler

    def _train_epoch(self, dataset, loader, optimizer, scheduler, scaler, epoch):
        args = self.args
        self.model.train()
        total_loss, windows = 0.0, 0
        parameters = list(self.model.parameters())
        combine_checks = self.device.type == "cuda" and args.clip_grad > 0 and self.amp != "fp16"
        for index, batch in enumerate(loader, 1):
            horizon = int(self.horizon_rng.choice(self.horizons))
            optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                prediction, target = self._forward(batch, dataset, horizon)
                prediction, target = prediction.float(), target.float()
                loss = F.mse_loss(prediction, target)
                if args.mae_weight:
                    loss = loss + args.mae_weight * F.l1_loss(prediction, target)
            if not combine_checks:
                batch_loss = loss.detach().item()
                if not math.isfinite(batch_loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, H={horizon}")
            scaler.scale(loss).backward()
            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                if combine_checks:
                    gradients = [param.grad for param in parameters if param.grad is not None]
                    total_norm = torch.nn.utils.get_total_norm(gradients)
                    if total_norm.device != loss.device:
                        total_norm = total_norm.to(loss.device)
                    batch_loss, norm = torch.stack((loss.detach(), total_norm)).tolist()
                    if not math.isfinite(batch_loss) or not math.isfinite(norm):
                        raise FloatingPointError(f"Non-finite loss or gradient at epoch {epoch}, H={horizon}")
                    torch.nn.utils.clip_grads_with_norm_(parameters, args.clip_grad, total_norm)
                else:
                    torch.nn.utils.clip_grad_norm_(
                        parameters, args.clip_grad, error_if_nonfinite=self.amp != "fp16",
                    )
            scaler.step(optimizer)
            scaler.update()
            if args.schedule == "one_cycle":
                scheduler.step()
            count = target.size(0)
            total_loss += batch_loss * count
            windows += count
            if args.log_interval and (index % args.log_interval == 0 or index == len(loader)):
                print(f"  Epoch {epoch} batch {index}/{len(loader)} | loss={total_loss / windows:.7f}", flush=True)
        return total_loss / windows

    @staticmethod
    def _scaler(dataset):
        return {"mean": dataset.scaler.mean.tolist(), "std": dataset.scaler.std.tolist()}

    def _load_model(self, checkpoint, dataset=None, resume=False):
        expected = MODEL_OPTIONS if dataset is None else MODEL_OPTIONS + DATA_OPTIONS
        if resume:
            expected += TRAIN_OPTIONS
        changed = [name for name in expected if checkpoint["args"][name] != getattr(self.args, name)]
        if resume and checkpoint["args"].get("fused_optimizer", False) != getattr(self.args, "fused_optimizer", False):
            changed.append("fused_optimizer")
        if changed:
            raise ValueError("Checkpoint settings differ: " + ", ".join(changed))
        if checkpoint["horizons"] != self.horizons:
            raise ValueError("The checkpoint uses different forecast horizons")
        if dataset is not None:
            if checkpoint["columns"] != list(dataset.columns):
                raise ValueError("Dataset columns differ from the checkpoint")
            for name, values in self._scaler(dataset).items():
                saved = checkpoint["scaler"][name]
                if len(saved) != len(values) or not np.allclose(saved, values, rtol=1e-6, atol=1e-7):
                    raise ValueError(f"Training scaler differs from the checkpoint ({name})")
        self.model.load_state_dict(checkpoint["model"])

    def _rng_state(self, loader):
        algorithm, keys, position, has_gauss, cached = np.random.get_state()
        state = {
            "python": random.getstate(),
            "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
            "torch": torch.get_rng_state(),
            "horizon": self.horizon_rng.bit_generator.state,
            "loader": loader.generator.get_state(),
        }
        if self.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.device)
        return state

    def _restore_rng(self, state, loader):
        random.setstate(state["python"])
        algorithm, keys, position, has_gauss, cached = state["numpy"]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
        torch.set_rng_state(state["torch"])
        self.horizon_rng.bit_generator.state = state["horizon"]
        loader.generator.set_state(state["loader"])
        if self.device.type == "cuda" and "cuda" in state:
            torch.cuda.set_rng_state(state["cuda"], self.device)

    def _resume(self, path, dataset, loader, optimizer, scheduler, scaler, best_path):
        args = self.args
        checkpoint = load_checkpoint(path)
        if args.schedule in {"cosine", "one_cycle"} and checkpoint["args"]["train_epochs"] != args.train_epochs:
            raise ValueError(f"{args.schedule} resume requires the original total epochs")
        self._load_model(checkpoint, dataset, resume=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None:
            state = checkpoint["scheduler"]
            if args.schedule == "one_cycle" and state["total_steps"] != args.train_epochs * len(loader):
                raise ValueError("one_cycle resume requires the original number of batches")
            scheduler.load_state_dict(state)
        scaler.load_state_dict(checkpoint["grad_scaler"])
        self._restore_rng(checkpoint["rng"], loader)

        if checkpoint["epoch"] == checkpoint["best_epoch"]:
            atomic_torch_save(checkpoint, best_path)
        else:
            source_best = Path(path).with_name("checkpoint.pth")
            if source_best.resolve() != best_path.resolve():
                atomic_torch_save(load_checkpoint(source_best), best_path)
        return checkpoint

    def train(self, setting):
        args = self.args
        if min(args.train_epochs, args.patience) < 1:
            raise ValueError("Training epochs and patience must be positive")
        if args.selection_metric == "max_normalized_error":
            references = (args.checkpoint_ref_mse, args.checkpoint_ref_mae)
            if len(self.horizons) != 1 or any(
                value is None or not math.isfinite(value) or value <= 0 for value in references
            ):
                raise ValueError("max_normalized_error requires one horizon and positive finite MSE/MAE references")
        train_data, train_loader = self._get_data("train")
        if getattr(args, "cuda_sampled_train", False):
            train_loader = CudaSampledTrainLoader(train_loader, self.device, args.train_channel_sample,
                                                  train_stride=args.train_stride)
        separate_validation = args.joint_full_window_val and len(self.horizons) > 1
        validation = (
            [(*self._get_data("val", horizon), [horizon]) for horizon in self.horizons]
            if separate_validation else [(*self._get_data("val"), self.horizons)]
        )
        checkpoint_dir = Path(args.checkpoints) / setting
        best_path = checkpoint_dir / "checkpoint.pth"
        last_path = checkpoint_dir / "last.pth"
        if not args.resume and not args.overwrite and (best_path.exists() or last_path.exists()):
            raise FileExistsError(f"{setting} already contains checkpoints. Use --resume or --overwrite.")

        optimizer, scheduler = self._make_optimizer(len(train_loader))
        if hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=self.amp == "fp16")
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=self.amp == "fp16")

        data_state = {
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "columns": list(train_data.columns),
            "scaler": self._scaler(train_data),
            "horizons": self.horizons,
        }
        start, best_epoch, bad_epochs = 0, 0, 0
        best_score, best_val = math.inf, None
        if args.resume:
            checkpoint = self._resume(args.resume, train_data, train_loader, optimizer, scheduler, scaler, best_path)
            start = checkpoint["epoch"]
            best_epoch = checkpoint["best_epoch"]
            best_score, best_val = checkpoint["best_score"], checkpoint["best_val"]
            bad_epochs = checkpoint["bad_epochs"]

        for epoch in range(start + 1, args.train_epochs + 1):
            if bad_epochs >= args.patience:
                break
            loss = self._train_epoch(train_data, train_loader, optimizer, scheduler, scaler, epoch)
            scores = {}
            for dataset, loader, horizons in validation:
                scores.update(self._evaluate(dataset, loader, horizons))
            mse = self._average(scores, "mse")
            mae = self._average(scores, "mae")
            score = mse
            if args.selection_metric == "max_normalized_error":
                score = max(mse / args.checkpoint_ref_mse, mae / args.checkpoint_ref_mae)
            improved = score < best_score - args.min_delta
            if improved:
                best_score, best_val, best_epoch = score, mse, epoch
                bad_epochs = 0
            else:
                bad_epochs += 1

            lr = optimizer.param_groups[0]["lr"]
            if args.schedule == "delayed_decay" and bad_epochs < args.patience:
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * 0.9 ** max(epoch - 3, 0)
            elif args.schedule in {"cosine", "half_decay"}:
                scheduler.step()

            checkpoint = {
                **data_state,
                "model": self.model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "grad_scaler": scaler.state_dict(),
                "rng": self._rng_state(train_loader),
                "epoch": epoch, "best_epoch": best_epoch, "best_score": best_score,
                "best_val": best_val, "bad_epochs": bad_epochs,
            }
            atomic_torch_save(checkpoint, last_path, replica=best_path if improved else None)
            print(f"Epoch {epoch}/{args.train_epochs} | loss={loss:.7f} | "
                  f"val MSE={mse:.7f} MAE={mae:.7f} | lr={lr:.3g}{' *best' if improved else ''}", flush=True)

        self._load_model(load_checkpoint(best_path), train_data)
        return self.model

    def test(self, setting):
        args = self.args
        dataset, loader = self._get_data("test")
        checkpoint_path = args.checkpoint_path or Path(args.checkpoints) / setting / "checkpoint.pth"
        checkpoint = load_checkpoint(checkpoint_path)
        self._load_model(checkpoint, dataset)

        result_dir = Path(args.results) / setting
        if args.save_predictions:
            result_dir.mkdir(parents=True, exist_ok=True)
        predictor = None
        fast = getattr(args, "fast_test", False)
        compile_chunks = getattr(args, "compile_test", False)
        replay_graph = getattr(args, "cuda_graph_test", False)
        device_windows = getattr(args, "test_cuda_windows", None)
        precision = args.eval_amp or self.amp
        if fast or compile_chunks or replay_graph:
            if self.device.type != "cuda" or len(self.horizons) != 1:
                raise ValueError("Accelerated TEST requires CUDA and a single horizon")
        if fast:
            wide = dataset.n_channels >= 256
            precision = "fp16" if wide else "none"
            replay_graph = replay_graph or not wide
            if device_windows is None:
                device_windows = wide
        if replay_graph and compile_chunks:
            raise ValueError("Choose CUDA Graph replay or compiled TEST chunks")
        if replay_graph:
            dtype = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
            predictor = CudaGraphForecast(self.model, loader.batch_size, dtype)
        if compile_chunks:
            if precision != "fp16":
                raise ValueError("--compile_test requires FP16 TEST precision")
            predictor = CompiledForecast(self.model, loader.batch_size)
        if device_windows:
            loader = CudaTimelineLoader(loader, self.device)
        self.model.eval()
        cache_scope = self._autocast(precision) if fast or compile_chunks or replay_graph else nullcontext()
        with cache_scope:
            scores = self._evaluate(dataset, loader, self.horizons, result_dir if args.save_predictions else None,
                                    predictor=predictor, eval_precision=precision)
        columns = [dataset.columns[dataset.target_index]] if args.features == "MS" else list(dataset.columns)
        metrics = {
            "mse": self._average(scores, "mse"),
            "mae": self._average(scores, "mae"),
            "per_horizon": scores,
            "scale": "training-standardized" if args.scale else "original",
            "test_windows": len(dataset),
            "prediction_columns": columns,
            "checkpoint_epoch": checkpoint["epoch"],
            "best_epoch": checkpoint["best_epoch"],
            "best_validation_mse": checkpoint["best_val"],
        }
        atomic_json_save(metrics, result_dir / "metrics.json")
        for horizon, row in scores.items():
            print(f"Test H={horizon}: MSE={row['mse']:.7f}, MAE={row['mae']:.7f}", flush=True)
        return metrics

