import argparse
import re
from pathlib import Path


def as_bool(value):
    value = str(value).lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected 1/0 or true/false")


def build_parser():
    parser = argparse.ArgumentParser(description="TimeBelief long-term forecasting")

    run = parser.add_argument_group("experiment")
    run.add_argument("--is_training", type=int, choices=(0, 1), default=1)
    run.add_argument("--model_id", default="TimeBelief", help="Run label")
    run.add_argument("--setting", help="Run directory name")
    run.add_argument("--itr", type=int, default=1)
    run.add_argument("--seed", type=int, default=2026)

    data = parser.add_argument_group("data and forecast")
    data.add_argument("--data", choices=("ETTh1", "ETTh2", "ETTm1", "ETTm2", "custom"), default="ETTh1")
    data.add_argument("--root_path", default="./dataset/ETT-small")
    data.add_argument("--data_path", default="ETTh1.csv")
    data.add_argument("--features", choices=("M", "MS", "S"), default="M")
    data.add_argument("--target", default="OT")
    data.add_argument("--scale", type=as_bool, default=True)
    data.add_argument("--seq_len", type=int, choices=(96,), default=96)
    data.add_argument("--label_len", type=int, default=0)
    data.add_argument("--pred_len", type=int, default=96)
    data.add_argument("--train_horizons", nargs="+", type=int)
    data.add_argument("--enc_in", type=int, help="Expected channel count")
    data.add_argument("--use_calendar", type=as_bool, default=False)
    data.add_argument("--allow_irregular_timestamps", type=as_bool, default=False)

    model = parser.add_argument_group("model")
    model.add_argument("--patch_len", type=int, default=16)
    model.add_argument("--stride", type=int, default=8)
    model.add_argument("--padding_patch", choices=("end", "none"), default="end")
    model.add_argument("--d_model", type=int, default=64)
    model.add_argument("--n_heads", type=int, default=4)
    model.add_argument("--d_ff", type=int, default=128)
    model.add_argument("--e_layers", type=int, default=2)
    model.add_argument("--dropout", type=float, default=0.1)
    model.add_argument("--head_dropout", type=float, default=0.0)
    model.add_argument("--revin", type=as_bool, default=True)
    model.add_argument("--revin_affine", type=as_bool, default=False)
    model.add_argument("--subtract_last", type=as_bool, default=False)
    model.add_argument("--ridge", type=float, default=1.0)
    model.add_argument("--query_scale", type=float, default=0.5)
    model.add_argument("--batch_norm", type=as_bool, default=False)
    model.add_argument("--difference_embedding", type=as_bool, default=True)
    model.add_argument("--readout_norm", type=as_bool, default=False)
    model.add_argument("--absolute_head", type=as_bool, default=False,
                       help="Use the first head rows for shorter forecasts")
    model.add_argument("--stats_absolute", type=as_bool, default=True)
    model.add_argument("--stat_hidden", type=int, default=16)
    model.add_argument("--belief_q_level", type=float, default=0.001)
    model.add_argument("--belief_q_trend", type=float, default=1e-5)
    model.add_argument("--belief_hidden", type=int, default=16)

    train = parser.add_argument_group("training")
    train.add_argument("--batch_size", type=int, default=16)
    train.add_argument("--train_epochs", type=int, default=30)
    train.add_argument("--patience", type=int, default=5)
    train.add_argument("--min_delta", type=float, default=0.0)
    train.add_argument("--fused_optimizer", type=as_bool, default=False,
                       help="Use the CUDA fused implementation of Adam or AdamW")
    train.add_argument("--learning_rate", type=float, default=1e-4)
    train.add_argument("--optimizer", type=str.lower, choices=("adamw", "adam"), default="adamw")
    train.add_argument("--weight_decay", type=float, default=1e-4)
    train.add_argument("--clip_grad", type=float, default=1.0)
    train.add_argument("--mae_weight", type=float, default=0.0)
    train.add_argument("--schedule", choices=("cosine", "constant", "half_decay",
                                               "delayed_decay", "one_cycle"), default="cosine")
    train.add_argument("--pct_start", type=float, default=0.3)
    train.add_argument("--train_stride", type=int, default=1)
    train.add_argument("--train_channel_sample", type=int, default=0)
    train.add_argument("--cuda_sampled_train", type=as_bool, default=False,
                       help="Keep channel-sampled training windows on CUDA")
    train.add_argument("--drop_last_train", type=as_bool, default=False)
    train.add_argument("--train_affine_scale_std", type=float, default=0.0)
    train.add_argument("--train_affine_shift_std", type=float, default=0.0)
    train.add_argument("--train_only", type=as_bool, default=False)
    train.add_argument("--resume", help="Continue training from last.pth")
    train.add_argument("--initial_checkpoint", help="Initialize model weights from a checkpoint")
    train.add_argument("--overwrite", type=as_bool, default=False)
    train.add_argument("--selection_metric", choices=("mse", "max_normalized_error"), default="mse")
    train.add_argument("--checkpoint_ref_mse", type=float)
    train.add_argument("--checkpoint_ref_mae", type=float)

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument("--checkpoint_path", help="Checkpoint file for --is_training 0")
    evaluation.add_argument("--checkpoints", default="./checkpoints")
    evaluation.add_argument("--results", default="./results")
    evaluation.add_argument("--fast_test", type=as_bool, default=False,
                            help="Use CUDA Graph replay, or FP16 with at least 256 channels")
    evaluation.add_argument("--eval_batch_size", type=int, default=0)
    evaluation.add_argument("--cuda_graph_test", type=as_bool, default=False,
                            help="Replay full evaluation batches with a CUDA Graph")
    evaluation.add_argument("--test_cuda_windows", type=as_bool, default=None,
                            help="Keep evaluation windows on CUDA")
    evaluation.add_argument("--compile_test", type=as_bool, default=False,
                            help="Compile full FP16 CUDA evaluation batches with Inductor")
    evaluation.add_argument("--val_stride", type=int, default=1)
    evaluation.add_argument("--joint_full_window_val", type=as_bool, default=False)
    evaluation.add_argument("--inverse_metrics", type=as_bool, default=False)
    evaluation.add_argument("--save_predictions", type=as_bool, default=False)

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--use_gpu", type=as_bool, default=True)
    runtime.add_argument("--gpu", type=int, default=0)
    runtime.add_argument("--amp", choices=("none", "bf16", "fp16"), default="none")
    runtime.add_argument("--eval_amp", choices=("none", "bf16", "fp16"))
    runtime.add_argument("--num_workers", type=int, default=4)
    runtime.add_argument("--cpu_threads", type=int, default=4)
    runtime.add_argument("--pin_memory", type=as_bool, default=True)
    runtime.add_argument("--persistent_workers", type=as_bool, default=False)
    runtime.add_argument("--channel_chunk_size", type=int, default=256)
    runtime.add_argument("--gradient_checkpointing", type=as_bool, default=False)
    runtime.add_argument("--deterministic", type=as_bool, default=False)
    runtime.add_argument("--log_interval", type=int, default=100)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.train_horizons:
        if min(args.train_horizons) < 1:
            parser.error("Training horizons must be positive.")
        args.train_horizons = sorted(set(args.train_horizons))
        args.pred_len = args.train_horizons[-1]
    if min(args.pred_len, args.itr) < 1 or not 0 <= args.label_len <= args.seq_len:
        parser.error("Invalid forecast length, label length or run count.")
    if args.resume and args.initial_checkpoint:
        parser.error("Choose either --resume or --initial_checkpoint.")
    if args.resume and not args.setting:
        args.setting = Path(args.resume).parent.name
    if (args.setting or args.resume or args.checkpoint_path) and args.itr != 1:
        parser.error("A named run or checkpoint requires --itr 1.")
    if args.checkpoint_path and args.is_training:
        parser.error("--checkpoint_path requires --is_training 0.")
    if (args.resume or args.initial_checkpoint) and not args.is_training:
        parser.error("--resume and --initial_checkpoint require training mode.")
    if args.setting and (args.setting in {".", ".."} or re.search(r'[<>:"/\\|?*]', args.setting)):
        parser.error("--setting must be a directory name.")
    return args


def make_setting(args):
    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", args.model_id).strip(".-") or "TimeBelief"
    horizons = args.train_horizons or [args.pred_len]
    horizon = "-".join(map(str, horizons))
    return f"{label}_{args.data}_L{args.seq_len}_H{horizon}_s{args.seed}"


def main(argv=None):
    args = parse_args(argv)

    import torch
    from exp.exp_main import Exp_Main

    torch.set_num_threads(args.cpu_threads)
    for seed in range(args.seed, args.seed + args.itr):
        args.seed = seed
        setting = args.setting or make_setting(args)
        print(f"Run: {setting}", flush=True)
        experiment = Exp_Main(args)
        if args.is_training:
            experiment.train(setting)
        if not args.is_training or not args.train_only:
            experiment.test(setting)


if __name__ == "__main__":
    main()
