"""Shape-based FLOP estimates for eager PyTorch forwards."""

from collections import Counter
import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode


_LAYOUT = set("""
    alias alias_copy as_strided as_strided_copy as_strided_ broadcast_tensors cat chunk clone
    concat contiguous copy copy_ detach detach_ diagonal diagonal_copy embedding expand
    expand_as expand_copy flatten flip gather index index_add_unsafe index_copy index_copy_
    index_fill index_fill_ index_put index_put_ index_select lift lift_fresh lift_fresh_copy
    masked_select movedim moveaxis narrow narrow_copy numpy_T permute permute_copy reshape
    reshape_as resize_ repeat roll scatter scatter_ select select_copy select_scatter slice slice_copy slice_scatter
    split split_with_sizes squeeze squeeze_ squeeze_copy stack t t_copy take take_along_dim
    tile transpose transpose_ transpose_copy unbind unfold unfold_copy unflatten unsqueeze
    unsqueeze_ unsqueeze_copy view view_as view_as_complex view_as_real view_copy _conj _neg_view
    _reshape_alias _to_copy _unsafe_index _unsafe_index_put _unsafe_view to resolve_conj
    resolve_neg constant_pad_nd reflection_pad1d reflection_pad2d reflection_pad3d
    replication_pad1d replication_pad2d replication_pad3d pad circular_pad _pad_circular
""".split())
_CONTROL = set("""
    all any argmax argmin argsort bitwise_and bitwise_left_shift bitwise_not bitwise_or
    bitwise_right_shift bitwise_xor clamp clamp_ clamp_max clamp_max_ clamp_min clamp_min_
    eq equal ge gt isfinite isinf isnan isneginf isposinf le logical_and logical_not
    logical_or logical_xor lt masked_fill masked_fill_ max maximum min minimum mode median
    fmax fmin ne nonzero nonzero_static searchsorted sign signbit sort topk unique where
    _assert_async _assert_scalar _local_scalar_dense adaptive_max_pool1d adaptive_max_pool2d
    adaptive_max_pool3d amax amin aminmax max_pool1d max_pool2d max_pool2d_with_indices
    max_pool3d max_pool3d_with_indices kthvalue
""".split())
_CONSTRUCTION = set("""
    arange empty empty_like empty_strided eye full full_like iota linspace new_empty
    new_empty_strided new_full new_ones new_zeros ones ones_like scalar_tensor zeros
    zeros_like fill fill_ zero_ one_hot set_ dropout native_dropout
""".split())

_ELEMENTWISE = {
    op: 1 for op in """
    abs acos acosh asin asinh atan atan2 atanh ceil cos cosh div divide erf erfc exp exp2
    expm1 floor floor_divide frac log log10 log1p log2 mul multiply neg negative positive
    pow reciprocal relu remainder round rsqrt sin sinh sqrt square tan tanh true_divide trunc
    """.split()
}
_ELEMENTWISE.update(sigmoid=4, silu=5, hardtanh=1, leaky_relu=2, addcdiv=3, addcmul=3,
                    lerp=3, hardsigmoid=3, hardswish=4, softplus=4)
_MATRIX = {"mm", "matmul", "mv", "bmm", "dot", "vdot", "_int_mm"}


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for value in obj:
            yield from _tensors(value)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _tensors(value)


def _float(tensor):
    return tensor.is_floating_point() or tensor.is_complex()


def _arg(args, kwargs, name, index, default=None):
    if name in kwargs:
        return kwargs[name]
    return args[index] if len(args) > index else default


def _elementwise(name, args, kwargs, out):
    if name in {"add", "sub", "rsub"}:
        alpha = _arg(args, kwargs, "alpha", 2, 1)
        return out.numel() * (int(alpha != 1) + 1) * (2 if out.is_complex() else 1)
    if name == "gelu":
        approximate = _arg(args, kwargs, "approximate", 1, "none")
        if approximate in {"none", "tanh"}:
            return out.numel() * (9 if approximate == "tanh" else 5)
        return None
    if name not in _ELEMENTWISE:
        return None
    if out.is_complex():
        cost = {"mul": 6, "multiply": 6, "neg": 2, "negative": 2,
                "positive": 0, "square": 6}.get(name)
        return None if cost is None else out.numel() * cost
    if name == "abs" and args[0].is_complex():
        return 4 * out.numel()
    return _ELEMENTWISE[name] * out.numel()


def _einsum(args, kwargs, out):
    equation = _arg(args, kwargs, "equation", 0).replace(" ", "")
    tensors = _arg(args, kwargs, "tensors", 1)
    if "..." in equation or len(tensors) > 2:
        return None
    pieces = equation.split("->")
    axes = pieces[0].split(",")
    seen = Counter("".join(axes))
    result = pieces[1] if len(pieces) == 2 else "".join(
        axis for axis in seen if seen[axis] == 1
    )
    extents = {}
    for tensor, labels in zip(tensors, axes):
        if len(labels) != tensor.ndim:
            return None
        for label, extent in zip(labels, tensor.shape):
            extents[label] = max(extent, extents.get(label, 1))
    reduced = set(extents).difference(result)
    accumulations = math.prod(extents[axis] for axis in reduced)
    if len(tensors) == 1:
        return out.numel() * max(0, accumulations - 1) * (2 if out.is_complex() else 1)
    if not reduced:
        return out.numel() * (6 if out.is_complex() else 1)
    # The supported model contractions all sum dimensions shared by both inputs.
    if not reduced.issubset(set(axes[0]).intersection(axes[1])):
        return None
    return out.numel() * accumulations * (8 if out.is_complex() else 2)


def _matmul(name, args, kwargs, out):
    n = out.numel()
    mac = 8 if out.is_complex() else 2
    if name == "einsum":
        return _einsum(args, kwargs, out)
    if name in _MATRIX:
        k = args[0].shape[-1]
        return mac * n * k
    if name == "linear":
        return mac * n * args[0].shape[-1] + (n if _arg(args, kwargs, "bias", 2) is not None else 0)
    if name in {"addmm", "addmv", "baddbmm", "addbmm", "addr"}:
        k = 1 if name == "addr" else args[1].shape[-1]
        if name == "addbmm":
            k *= args[1].shape[0]
        alpha = kwargs.get("alpha", 1)
        beta = kwargs.get("beta", 1)
        extra = int(alpha != 1) + int(beta != 0) + int(beta not in (0, 1))
        return n * (mac * k + extra * (2 if out.is_complex() else 1))
    return None


def _convolution(name, args, kwargs, out):
    if name in {"convolution", "_convolution"}:
        if _arg(args, kwargs, "transposed", 6, False):
            return None
    elif name not in {"conv1d", "conv2d", "conv3d", "cudnn_convolution", "mkldnn_convolution"}:
        return None
    if out.is_complex():
        return None
    filter_shape = args[1].shape
    kernel_work = math.prod(filter_shape[1:])
    bias = None if name == "cudnn_convolution" else _arg(args, kwargs, "bias", 2)
    return out.numel() * (2 * kernel_work + int(bias is not None))


def _reductions(name, args, kwargs, out):
    samples = args[0].numel()
    groups = out.numel()
    if name in {"sum", "nansum", "prod"}:
        scale = 1 if not out.is_complex() else (6 if name == "prod" else 2)
        return max(0, samples - groups) * scale
    if name in {"mean", "nanmean"}:
        return samples * (2 if out.is_complex() else 1)
    if name in {"var", "var_mean", "std", "std_mean"}:
        if args[0].is_complex():
            return None
        return 4 * samples + (groups if name.startswith("std") else 0)
    if name in {"cumsum", "cumprod"}:
        dim = _arg(args, kwargs, "dim", 1)
        span = 1 if args[0].ndim == 0 else args[0].shape[dim]
        groups = samples // span if span else 0
        return (samples - groups) * (
            1 if not out.is_complex() else (6 if name == "cumprod" else 2)
        )
    if name in {"_softmax", "_safe_softmax", "softmax", "special_softmax"}:
        groups = samples // args[0].shape[_arg(args, kwargs, "dim", 1)] if samples else 0
        return 4 * samples - groups
    if name in {"_log_softmax", "log_softmax", "special_log_softmax"}:
        return 4 * samples
    if name == "logsumexp":
        return 3 * samples + groups
    if name in {"linalg_vector_norm", "norm"}:
        order = _arg(args, kwargs, "ord", 1, 2)
        if order is None:
            order = 2
        if not args[0].is_complex() and order in (1, 2, float("inf"), -float("inf")):
            return samples if math.isinf(order) else 2 * samples - (groups if order == 1 else 0)
    return None


def _normalization(name, args, kwargs, out):
    n = out.numel()
    if name in {"native_layer_norm", "layer_norm", "_fused_rms_norm", "rms_norm"}:
        shape = _arg(args, kwargs, "normalized_shape", 1)
        groups = n // math.prod(shape)
        gain = _arg(args, kwargs, "weight", 2)
        bias = _arg(args, kwargs, "bias", 3) if "rms" not in name else None
        per_element = (3 if "rms" in name else 6) + int(gain is not None) + int(bias is not None)
        return per_element * n + 2 * groups
    if "batch_norm" in name and not name.endswith("backward"):
        if name == "_native_batch_norm_legit_no_training":
            training = False
        else:
            training = _arg(args, kwargs, "training", 5, False)
        groups = out.shape[1] if out.ndim >= 2 else out.shape[0]
        gain = _arg(args, kwargs, "weight", 1)
        bias = _arg(args, kwargs, "bias", 2)
        return (6 if training else 2) * n + (3 * groups) + n * (
            int(gain is not None) + int(bias is not None)
        )
    if name in {"native_group_norm", "group_norm"}:
        groups_per_batch = _arg(
            args, kwargs, "group", 6 if name == "native_group_norm" else 1
        )
        groups = groups_per_batch * out.shape[0]
        offset = 1 if name == "native_group_norm" else 2
        has_weight = _arg(args, kwargs, "weight", offset) is not None
        has_bias = _arg(args, kwargs, "bias", offset + 1) is not None
        return (6 + int(has_weight) + int(has_bias)) * n + 2 * groups
    return None


def _attention(name, args, kwargs, out):
    if "scaled_dot_product" not in name or name.endswith("backward"):
        return None
    query, key, value = args[:3]
    if min(query.ndim, key.ndim, value.ndim) < 3:
        return None
    query_rows = out.numel() // out.shape[-1]
    scores = query_rows * key.shape[-2]
    dot_dimensions = query.shape[-1] + value.shape[-1]
    # Some fused variants use the fourth positional argument for dropout.
    # The generic SDPA and efficient variants take a tensor mask in this slot.
    mask = kwargs.get("attn_mask", kwargs.get("attn_bias"))
    if mask is None and len(args) > 3 and isinstance(args[3], torch.Tensor):
        mask = args[3]
    has_float_bias = isinstance(mask, torch.Tensor) and mask.is_floating_point()
    return scores * (2 * dot_dimensions + 5 + int(has_float_bias)) - query_rows


def _spectral_and_factorization(name, args, kwargs, out):
    if name in {"_fft_r2c", "_fft_c2r", "_fft_c2c"}:
        real = name != "_fft_c2c"
        logical = out if name == "_fft_c2r" else args[0]
        dims = _arg(args, kwargs, "dim", 1)
        volume = math.prod(logical.shape[axis] for axis in dims)
        return round((2.5 if real else 5.0) * logical.numel() * math.log2(volume))
    if name in {"fft_fft", "fft_ifft", "fft_rfft", "fft_irfft", "fft_hfft", "fft_ihfft"}:
        real = name not in {"fft_fft", "fft_ifft"}
        axis = _arg(args, kwargs, "dim", 2, -1)
        logical = out if name in {"fft_irfft", "fft_hfft", "fft_fft", "fft_ifft"} else args[0]
        extent = _arg(args, kwargs, "n", 1) or logical.shape[axis]
        batches = logical.numel() // logical.shape[axis]
        return round((2.5 if real else 5.0) * batches * extent * math.log2(extent))
    if name in {"linalg_cholesky_ex", "linalg_cholesky", "cholesky"}:
        n = args[0].shape[-1]
        batch = args[0].numel() // (n * n)
        if args[0].is_complex():
            return None
        # n diagonal square roots plus n(n-1)/2 divisions and dot products.
        return batch * (n * (n + 1) * (2 * n + 1) // 6)
    if name in {"linalg_solve_triangular", "triangular_solve"}:
        mat = args[0] if name == "linalg_solve_triangular" else args[1]
        if mat.is_complex():
            return None
        n = mat.shape[-1]
        unit_diagonal = kwargs.get("unitriangular", False)
        return out.numel() * (n - int(unit_diagonal))
    return None


def _accumulation(name, args, kwargs, out):
    if name in {"index_add", "scatter_add", "index_reduce"}:
        if name == "index_reduce":
            return None
        source = _arg(args, kwargs, "source" if name == "index_add" else "src", 3)
        alpha = kwargs.get("alpha", 1)
        return source.numel() * (1 + int(alpha != 1)) * (2 if out.is_complex() else 1)
    if name in {"index_put", "_unsafe_index_put"} and _arg(args, kwargs, "accumulate", 3, False):
        values = _arg(args, kwargs, "values", 2)
        return values.numel() * (2 if out.is_complex() else 1)
    return None


def _cost(name, args, kwargs, output):
    outputs = list(_tensors(output))
    if not outputs:
        return 0
    out = outputs[0]
    operands = [*list(_tensors(args)), *list(_tensors(kwargs))]
    if not any(_float(tensor) for tensor in (*operands, *outputs)):
        return 0
    if name in {"index_put_", "index_put", "_unsafe_index_put"}:
        return _accumulation("index_put", args, kwargs, out) or 0
    if name in _LAYOUT or name in _CONTROL or name in _CONSTRUCTION or not out.numel():
        return 0
    # Out-of-place and in-place variants execute the same scalar arithmetic.
    name_without_inplace = name[:-1] if name.endswith("_") else name
    for rule in (
        _matmul, _convolution, _attention, _normalization, _reductions,
        _spectral_and_factorization, _accumulation, _elementwise,
    ):
        count = rule(name_without_inplace, args, kwargs, out)
        if count is not None:
            return int(count)
    return None


class _FlopCounter(TorchDispatchMode):
    def __init__(self):
        self.total = 0
        self.unsupported = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        label = func._schema.name
        namespace, _, name = label.partition("::")
        cost = _cost(name, args, kwargs, output) if namespace == "aten" else None
        if cost is None:
            self.unsupported.add(label)
        else:
            self.total += cost
        return output


def measure_flops(forward):
    """Estimate FLOPs for one eager evaluation forward, counting two per MAC."""
    counter = _FlopCounter()
    with torch.inference_mode(), counter:
        forward()
    if counter.unsupported:
        operators = ", ".join(sorted(counter.unsupported))
        raise ValueError(f"Unsupported FLOP operators: {operators}")
    return counter.total


def main():
    from models.TimeBelief import Model
    from run_longExp import parse_args

    args = parse_args()
    if args.enc_in is None or args.enc_in < 1:
        raise SystemExit("--enc_in must be a positive channel count.")

    torch.set_num_threads(args.cpu_threads)
    device = torch.device(f"cuda:{args.gpu}" if args.use_gpu else "cpu")
    model = Model(args).to(device=device, dtype=torch.float32).eval()
    history = torch.zeros(1, args.seq_len, args.enc_in, device=device, dtype=torch.float32)
    history_mark = future_mark = None
    if args.use_calendar:
        history_mark = history.new_zeros((1, args.seq_len, 5))
        future_mark = history.new_zeros((1, args.pred_len, 5))

    def forward():
        return model(history, horizon=args.pred_len, x_mark=history_mark, future_mark=future_mark)

    print(f"{measure_flops(forward) / 1e9:.6f} GFLOPs/window")


if __name__ == "__main__":
    main()
