"""Long-term forecasting with demand-conditioned attention and observed-state belief."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from layers.TimeBelief_layers import DemandCode, DemandMemory, TokenNorm


def observer_matrices(q_level, q_trend, length=96):
    """Build causal Kalman-filter coefficients in FP64.

    The first observation initializes the level, with zero trend and identity
    covariance. Rows map the history to innovations, the terminal state, and
    the state after sample 47. Centering the input translates only the level.
    """
    q_level, q_trend = float(q_level), float(q_trend)
    if length != 96 or not all(math.isfinite(q) and q > 0 for q in (q_level, q_trend)):
        raise ValueError('Belief observer requires 96 observations and positive finite process noise')
    A = torch.tensor([[1., 1.], [0., 1.]], dtype=torch.float64)
    I = torch.eye(2, dtype=torch.float64)
    Q = torch.diag(torch.tensor([q_level, q_trend], dtype=torch.float64))
    P = I.clone()
    W = torch.zeros(2, length, dtype=torch.float64)
    W[0, 0] = 1.
    errors, variances = [], []
    midpoint = None
    for t in range(1, length):
        prior_P = A @ P @ A.T + Q
        prior_W = A @ W
        S = prior_P[0, 0] + 1.
        K = prior_P[:, 0] / S
        e = -prior_W[0].clone()
        e[t] += 1.
        W = prior_W + K[:, None] * e[None, :]
        J = I.clone()
        J[:, 0] -= K
        P = J @ prior_P @ J.T + K[:, None] * K[None, :]
        errors.append(e)
        variances.append(S)
        if t == 47:
            midpoint = W.clone()
    E = torch.stack(errors)
    return dict(matrix=torch.cat((E, W, midpoint), dim=0),
                innovation_variance=torch.stack(variances), terminal_covariance=P)


class Model(nn.Module):
    """TimeBelief forecasting model."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(getattr(configs, "seq_len", 96))
        self.pred_len = int(getattr(configs, "pred_len", 96))
        self.patch_len = int(getattr(configs, "patch_len", 16))
        self.stride = int(getattr(configs, "stride", 8))
        self.width = int(getattr(configs, "d_model", 64))
        self.heads = int(getattr(configs, "n_heads", 4))
        self.depth = int(getattr(configs, "e_layers", 2))
        self.use_revin = bool(getattr(configs, "revin", True))
        self.affine = bool(getattr(configs, "revin_affine", False))
        self.subtract_last = bool(getattr(configs, "subtract_last", False))
        self.channel_chunk_size = int(getattr(configs, "channel_chunk_size", 256))
        self.gradient_checkpointing = bool(getattr(configs, "gradient_checkpointing", False))
        self.ridge = float(getattr(configs, "ridge", 1.0))
        self.query_scale = float(getattr(configs, "query_scale", 0.5))
        self.padding_patch = getattr(configs, "padding_patch", "end")
        dropout = float(getattr(configs, "dropout", 0.1))
        inner = int(getattr(configs, "d_ff", 2 * self.width))
        batch_norm = bool(getattr(configs, "batch_norm", False))
        self.difference_embedding = bool(getattr(configs, "difference_embedding", True))
        self.readout_norm = bool(getattr(configs, "readout_norm", False))
        self.use_calendar = bool(getattr(configs, "use_calendar", False))
        self.absolute_head = bool(getattr(configs, "absolute_head", False))
        if self.seq_len != 96:
            raise ValueError("TimeBelief requires 96 historical observations")
        if not 1 <= self.stride <= self.patch_len <= self.seq_len:
            raise ValueError("Require 1 <= stride <= patch_len <= seq_len")
        if self.padding_patch not in ("end", "none"):
            raise ValueError("padding_patch must be end or none")
        if self.ridge <= 0:
            raise ValueError("ridge must be positive")
        if self.depth < 1:
            raise ValueError("e_layers must be positive")
        self.token_count = (self.seq_len - self.patch_len) // self.stride + 1
        if self.padding_patch == "end":
            self.token_count += 1
        self.patch_embedding = nn.Linear(self.patch_len, self.width)
        if self.difference_embedding:
            self.delta_embedding = nn.Linear(self.patch_len, self.width, bias=False)
            self.delta_gate = nn.Parameter(torch.tensor(-2.0))
        self.position = nn.Parameter(torch.empty(1, self.token_count, self.width))
        nn.init.normal_(self.position, std=0.02)
        self.embedding_dropout = nn.Dropout(dropout)
        self.horizon_embedding = DemandCode(self.width)
        self.history_code = nn.Sequential(
            nn.Linear(8, self.width), nn.GELU(), nn.Linear(self.width, self.width)
        )
        self.condition_norm = nn.LayerNorm(self.width)
        self.demand_interaction = nn.Linear(self.width, self.width, bias=False)
        self.blocks = nn.ModuleList(
            [
                DemandMemory(
                    self.width, self.heads, inner, self.token_count, dropout,
                    self.ridge, self.query_scale,
                    batch_norm=batch_norm,
                )
                for _ in range(self.depth)
            ]
        )
        self.read_condition = nn.Linear(self.width, 2 * self.width)
        nn.init.normal_(self.read_condition.weight, std=0.01)
        nn.init.zeros_(self.read_condition.bias)
        self.final_norm = TokenNorm(self.width, batch_norm) if self.readout_norm else nn.Identity()
        self.head_dropout = nn.Dropout(float(getattr(configs, "head_dropout", 0.0)))
        self.forecast_head = nn.Linear(self.token_count * self.width, self.pred_len)
        # Shared RevIN affine parameters preserve variable-count portability.
        if self.affine:
            self.affine_log_scale = nn.Parameter(torch.zeros(1))
            self.affine_bias = nn.Parameter(torch.zeros(1))
        if self.use_calendar:
            self.calendar_encoding = nn.Sequential(
                nn.Linear(15, self.width), nn.GELU(), nn.Linear(self.width, self.width))
            self.calendar_request = nn.Sequential(
                nn.Linear(4 * self.width, self.width), nn.GELU(),
                nn.Linear(self.width, self.width))
            self.calendar_history_gate = nn.Parameter(torch.tensor(-1.0))
            self.calendar_demand_gate = nn.Parameter(torch.tensor(-1.0))

        self.stats_absolute = bool(getattr(configs, 'stats_absolute', True))
        stat_hidden = int(getattr(configs, 'stat_hidden', 16))
        if stat_hidden < 1:
            raise ValueError('stat_hidden must be positive')
        self.regime_code = nn.Sequential(
            nn.Linear(8, stat_hidden), nn.GELU(), nn.Linear(stat_hidden, self.width)
        )
        nn.init.normal_(self.regime_code[-1].weight, std=0.005)
        nn.init.zeros_(self.regime_code[-1].bias)
        self.regime_strength = nn.Parameter(torch.tensor(-1.0))

        self.belief_q_level = float(getattr(configs, 'belief_q_level', 0.001))
        self.belief_q_trend = float(getattr(configs, 'belief_q_trend', 0.00001))
        belief_hidden = getattr(configs, 'belief_hidden', 16)
        if isinstance(belief_hidden, bool) or int(belief_hidden) != belief_hidden or belief_hidden < 1:
            raise ValueError('belief_hidden must be a positive integer')
        self.belief_hidden = int(belief_hidden)
        # Isolate the observer projection's random initialization.
        with torch.random.fork_rng(devices=[]):
            self.belief_code = nn.Sequential(
                nn.Linear(8, self.belief_hidden),
                nn.GELU(),
                nn.Linear(self.belief_hidden, self.width),
            )
            nn.init.normal_(self.belief_code[-1].weight, std=0.005)
            nn.init.zeros_(self.belief_code[-1].bias)
            self.belief_strength = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
            observer = observer_matrices(self.belief_q_level, self.belief_q_trend, self.seq_len)
            for name, value in observer.items():
                value = value.float()
                if not torch.isfinite(value).all():
                    raise ValueError('Belief Q produces nonfinite FP32 observer constants')
                self.register_buffer('belief_' + name, value)

    @staticmethod
    def _history_features(series):
        centered = series - series.mean(dim=-1, keepdim=True)
        power = centered.square().mean(dim=-1).clamp_min(1e-5)
        delta = series[:, 1:] - series[:, :-1]
        quarter = max(series.shape[-1] // 4, 1)
        lag = min(24, quarter)
        corr_one = (centered[:, 1:] * centered[:, :-1]).mean(dim=-1) / power
        corr_lag = (centered[:, lag:] * centered[:, :-lag]).mean(dim=-1) / power
        return torch.stack(
            (
                series[:, -1],
                series[:, -quarter:].mean(dim=-1),
                series[:, :quarter].mean(dim=-1),
                (delta.square().mean(dim=-1) + 1e-5).sqrt(),
                delta.mean(dim=-1),
                corr_one,
                corr_lag,
                power.sqrt(),
            ),
            dim=-1,
        )

    def _regime_features(self, raw):
        """Summarize level and variation in the observation window."""
        raw = raw.detach().float()
        quarter = max(raw.shape[-1] // 4, 1)
        first, recent = raw[:, :quarter], raw[:, -quarter:]
        mean = raw.mean(dim=-1)
        variance = raw.var(dim=-1, unbiased=False)
        scale = (variance + 1e-5).sqrt()
        early_mean, recent_mean = first.mean(dim=-1), recent.mean(dim=-1)
        early_std = (first.var(dim=-1, unbiased=False) + 1e-5).sqrt()
        recent_std = (recent.var(dim=-1, unbiased=False) + 1e-5).sqrt()
        absolute = torch.stack(
            (mean / 3.0, scale.log() / 3.0, early_mean / 3.0, recent_mean / 3.0),
            dim=-1,
        ).tanh()
        if not self.stats_absolute:
            absolute = torch.zeros_like(absolute)
        relative = torch.stack(
            (
                (recent_mean - early_mean) / (3.0 * scale),
                (recent_std / early_std).log() / 3.0,
                (recent_std / scale).log() / 3.0,
            ),
            dim=-1,
        ).tanh()
        quiet = 1.0 / (1.0 + variance * 1e5)
        return torch.cat((absolute, relative, quiet[:, None]), dim=-1)

    def _belief_features(self, raw, horizon):
        raw = raw.detach().float()
        H = int(horizon)
        if raw.ndim != 2 or raw.shape[-1] != 96 or H < 1:
            raise ValueError('Belief context expects [series,96] and positive requested H')
        with torch.autocast(device_type=raw.device.type, enabled=False):
            # Translation equivariance avoids cancellation for large quiet levels.
            centered = raw - raw[:, :1]
            observed = F.linear(centered, self.belief_matrix.float())
            e = observed[:, :95]
            final, middle = observed[:, 95:97], observed[:, 97:99]
            recent = e[:, -24:]
            variance = raw.var(dim=-1, unbiased=False)
            raw_std = (variance + 1e-5).sqrt()
            error_power = e.square().mean(dim=-1)
            error_rms = (error_power + 1e-5).sqrt()
            calibration = (e.square() / self.belief_innovation_variance.float()).mean(dim=-1) + 1e-5
            P = self.belief_terminal_covariance.float()
            projected_variance = (
                P[0, 0]
                + 2 * H * P[0, 1]
                + H * H * P[1, 1]
                + H * self.belief_q_level
                + self.belief_q_trend * ((H - 1) * H * (2 * H - 1) / 6)
            )
            return torch.stack((
                (final[:, 0] - centered[:, -1]) / (3 * raw_std),
                H * final[:, 1] / (3 * raw_std),
                e[:, -1] / (3 * error_rms),
                recent.mean(dim=-1) / (3 * error_rms),
                ((recent.square().mean(dim=-1) + 1e-5) / (error_power + 1e-5)).log() / 3,
                torch.log1p(calibration * projected_variance / (variance + 1e-5)) / 3,
                (e[:, 1:] * e[:, :-1]).mean(dim=-1) / (3 * (error_power + 1e-5)),
                (final[:, 1] - middle[:, 1]) * 96 / (3 * raw_std),
            ), dim=-1).tanh()

    def _history_condition(self, series, raw_series, horizon):
        shape_history = self.history_code(self._history_features(series))
        regime = self.regime_strength.sigmoid() * self.regime_code(
            self._regime_features(raw_series)
        )
        belief = self.belief_strength.sigmoid() * self.belief_code(
            self._belief_features(raw_series, horizon)
        )
        return shape_history + regime + belief

    @staticmethod
    def _calendar_features(marks, multipliers=None):
        """Encode calendar fields as raw and periodic values."""
        if multipliers is None:
            multipliers = marks.new_tensor([11., 30., 6., 23., 59.])
        indices = (marks + 0.5) * multipliers
        month, day, weekday, hour, minute = indices.unbind(-1)
        cycles = torch.stack((month / 12., day / 31., weekday / 7.,
                              (hour + minute / 60.) / 24., minute / 60.), dim=-1)
        phase = cycles * (2.0 * math.pi)
        return torch.cat((marks, phase.sin(), phase.cos()), dim=-1)

    def _calendar_inputs(self, x_mark, future_mark, batch, horizon, device, dtype, multipliers=None):
        if x_mark is None or future_mark is None:
            raise ValueError("use_calendar=True requires x_mark and future_mark timestamps")
        if x_mark.shape != (batch, self.seq_len, 5):
            raise ValueError(f"Expected x_mark [{batch},{self.seq_len},5], got {tuple(x_mark.shape)}")
        if future_mark.shape != (batch, horizon, 5):
            raise ValueError(f"Expected future_mark [{batch},{horizon},5], got {tuple(future_mark.shape)}")
        historical = self.calendar_encoding(self._calendar_features(x_mark.to(device=device, dtype=dtype), multipliers))
        future = self.calendar_encoding(self._calendar_features(future_mark.to(device=device, dtype=dtype), multipliers))
        # Forecast origin, first/last target and target-interval phase together
        # define a request. Their joint code modulates the memory's Q, K and V.
        request = self.calendar_request(torch.cat((historical[:, -1], future[:, 0],
                                                  future.mean(dim=1), future[:, -1]), dim=-1))
        historical = self._pad_end(historical.transpose(1, 2))
        tokens = historical.unfold(-1, self.patch_len, self.stride).mean(dim=-1).transpose(1, 2)
        return self.calendar_history_gate.sigmoid() * tokens, self.calendar_demand_gate.sigmoid() * request

    def _pad_end(self, series):
        if self.padding_patch == "end":
            return F.pad(series, (0, self.stride), mode="replicate")
        return series

    def _predict_chunk(self, series, demand, horizon, calendar_tokens, raw_series):
        history = self._history_condition(series, raw_series, horizon)
        condition = history + demand + history * self.demand_interaction(demand).tanh()
        condition = self.condition_norm(condition)
        padded = self._pad_end(series[:, None]).squeeze(1)
        patches = padded.unfold(-1, self.patch_len, self.stride)
        tokens = self.patch_embedding(patches)
        if self.difference_embedding:
            delta = F.pad(series[:, 1:] - series[:, :-1], (1, 0))
            delta = self._pad_end(delta[:, None]).squeeze(1)
            tokens = tokens + self.delta_gate.sigmoid() * self.delta_embedding(
                delta.unfold(-1, self.patch_len, self.stride))
        if calendar_tokens is not None:
            tokens = tokens + calendar_tokens
        tokens = self.embedding_dropout(tokens + self.position)
        for block in self.blocks:
            tokens = block(tokens, condition)
        read_gain, read_bias = self.read_condition(demand).chunk(2, dim=-1)
        if demand.ndim == 2:
            read_gain, read_bias = read_gain[:, None], read_bias[:, None]
        tokens = self.final_norm(tokens)
        tokens = tokens * (1.0 + read_gain.tanh()) + read_bias
        flat = self.head_dropout(tokens.flatten(1))
        if horizon == self.pred_len:
            return self.forecast_head(flat)
        if self.absolute_head and horizon < self.pred_len:
            # Shorter requests share the configured head's first forecast steps.
            return F.linear(flat, self.forecast_head.weight[:horizon],
                            self.forecast_head.bias[:horizon])
        # Interpolate the head for a horizon outside the configured readout.
        weight = F.interpolate(self.forecast_head.weight.T[None], size=horizon,
                               mode="linear", align_corners=False)[0].T
        bias = F.interpolate(self.forecast_head.bias[None, None], size=horizon,
                             mode="linear", align_corners=False)[0, 0]
        return F.linear(flat, weight, bias)

    def prepare_graph_constants(self, history, horizon):
        descriptor = self.horizon_embedding.descriptor(
            horizon, self.seq_len, history.device, torch.float32)
        multipliers = history.new_tensor([11., 30., 6., 23., 59.]) if self.use_calendar else None
        return descriptor, multipliers

    def forward(self, x, horizon=None, x_mark=None, future_mark=None, *,
                graph_constants=None, predict_chunk=None):
        """Forecast [batch, horizon, channels] from observed time series."""
        if x.ndim != 3 or x.shape[1] != self.seq_len:
            raise ValueError(f'Expected [batch,{self.seq_len},channels], got {tuple(x.shape)}')
        horizon = self.pred_len if horizon is None else int(horizon)
        batch, _, channels = x.shape
        if min(horizon, batch, channels) < 1:
            raise ValueError('Horizon, batch and channels must be positive')
        x = x.float()
        raw_series = x.transpose(1, 2).reshape(batch * channels, self.seq_len)
        series = raw_series
        if self.use_revin:
            center = (x[:, -1:] if self.subtract_last else x.mean(dim=1, keepdim=True)).detach()
            scale = (x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
            normalized = (x - center) / scale
            if self.affine:
                normalized = normalized * self.affine_log_scale.exp() + self.affine_bias
            series = normalized.transpose(1, 2).reshape(batch * channels, self.seq_len)
        descriptor, multipliers = graph_constants if graph_constants is not None else (None, None)
        demand = self.horizon_embedding(horizon, self.seq_len, series.device, series.dtype, descriptor)
        calendar_tokens = calendar_demand = None
        if self.use_calendar:
            calendar_tokens, calendar_demand = self._calendar_inputs(
                x_mark, future_mark, batch, horizon, series.device, series.dtype, multipliers)
        step = self.channel_chunk_size if self.channel_chunk_size > 0 else series.shape[0]
        predict = self._predict_chunk if predict_chunk is None else predict_chunk
        predictions = []
        for start in range(0, series.shape[0], step):
            part = series[start:start + step]
            raw_part = raw_series[start:start + step]
            part_demand, part_calendar = demand, None
            if self.use_calendar:
                example = torch.arange(start, start + part.shape[0], device=series.device) // channels
                part_demand = demand + calendar_demand.index_select(0, example)
                part_calendar = calendar_tokens.index_select(0, example)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                prediction = checkpoint(predict, part, part_demand, horizon,
                                         part_calendar, raw_part, use_reentrant=False)
            else:
                prediction = predict(part, part_demand, horizon, part_calendar, raw_part)
            predictions.append(prediction)
        output = torch.cat(predictions).reshape(batch, channels, horizon).transpose(1, 2)
        if self.use_revin:
            if self.affine:
                output = (output - self.affine_bias) / self.affine_log_scale.exp()
            output = output * scale + center
        return output
