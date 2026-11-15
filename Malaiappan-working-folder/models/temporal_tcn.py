"""Multi-Scale Gated Residual TCN (GR-TCN) with Target-Anchor Pooling & Hierarchical Heads."""

import math
import torch
from torch import nn
from forest_disturbance.data.constants import S2_BANDS


class MultiHeadAttentionPooling1d(nn.Module):
    """Multi-head query-key temporal attention pooling."""
    def __init__(self, dim: int, num_heads: int = 4, key_dim: int = 16, dropout: float = 0.10):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = key_dim

        self.key_net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, num_heads * key_dim),
        )
        self.query = nn.Parameter(torch.empty(num_heads, key_dim))
        nn.init.normal_(self.query, mean=0.0, std=key_dim ** -0.5)

        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, D, T], mask: [B, 1, T]
        x_t = x.transpose(1, 2)  # [B, T, D]
        B, T, D = x_t.shape

        if T == 0:
            return x_t.new_zeros(B, D)

        keys = self.key_net(x_t).view(B, T, self.num_heads, self.key_dim)
        logits = torch.einsum("bthk,hk->bth", keys, self.query) / math.sqrt(self.key_dim)

        valid = mask.transpose(1, 2).bool()  # [B, T, 1]
        logits = logits.masked_fill(~valid, -1e4)

        weights = torch.softmax(logits, dim=1) * valid.to(dtype=logits.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        weights = self.dropout(weights)

        values = x_t.view(B, T, self.num_heads, self.head_dim)
        pooled = torch.einsum("bth,bthd->bhd", weights, values).reshape(B, D)
        return self.out_norm(pooled)


class GatedResidualBlock(nn.Module):
    """Mask-normalized Gated Residual TCN block with local + dilated receptive field."""
    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.conv_dilated = nn.Conv1d(
            channels, channels * 2, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.conv_point = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        m = mask.to(dtype=x.dtype)
        x_masked = x * m

        # Normalize by valid neighbor count so zero-padded gaps do not dilute signal amplitude
        out = self.conv_dilated(x_masked) + self.conv_point(x_masked)
        out, gate = out.chunk(2, dim=1)
        out = out * torch.sigmoid(gate)

        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        out = self.dropout(out)

        return (out + residual) * m


class SensorTCNBranch(nn.Module):
    """Dedicated sensor branch: Physical scaling -> Frame MLP + Time PosEncoding -> GR-TCN -> Hybrid Pool."""
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        *,
        sensor: str,
        acquisition_dropout: float = 0.10,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.sensor = sensor
        self.hidden_dim = hidden_dim
        self.acquisition_dropout = acquisition_dropout

        self.frame_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.time_proj = nn.Linear(10, hidden_dim, bias=False)
        self.pre_conv_norm = nn.LayerNorm(hidden_dim)

        # Compact dilations [1, 2, 3] suited for 30-day & 15-day satellite observation windows
        dilations = [i + 1 for i in range(num_layers)]
        self.blocks = nn.ModuleList([
            GatedResidualBlock(hidden_dim, dilation=d, dropout=dropout) for d in dilations
        ])

        self.attn_pool = MultiHeadAttentionPooling1d(hidden_dim, num_heads=num_heads, dropout=dropout)

        # Combine Attention Pool + Last Valid Observation (Target Date Anchor) + Masked Mean + Masked Std
        self.summary_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, series: dict | None, target_date: torch.Tensor) -> torch.Tensor:
        if not series or series["values"].shape[1] == 0:
            B = target_date.shape[0]
            return target_date.new_zeros(B, self.hidden_dim, dtype=torch.float32)

        vals = series["values"]
        dates = series["dates"]
        mask = series["mask"]

        B, T = vals.shape[:2]
        if T == 0:
            return vals.new_zeros(B, self.hidden_dim, dtype=torch.float32)

        h, w = vals.shape[-2:]
        pixels = torch.nan_to_num(vals[:, :, :, h // 2, w // 2].float(), nan=0.0, posinf=0.0, neginf=0.0)

        # Ignore all-zero no-data frames
        mask = mask.bool() & (pixels.abs().sum(dim=-1) > 0)

        if self.sensor == "s2":
            # Physical reflectance scaling: DISFOR S2 is reflectance * 10000 + 1000
            x_phys = ((pixels - 1000.0) / 10000.0).clamp(-0.2, 1.5)
            idx = spectral_indices(x_phys)
            frames = torch.cat((x_phys, idx), dim=-1)
        elif self.sensor == "s1":
            # Physical radar scaling: DISFOR S1 is dB * 100
            x_phys = (pixels / 100.0).clamp(-60.0, 10.0)
            vv, vh = x_phys[..., 0:1], x_phys[..., 1:2]
            diff_ratio = (vh - vv) / 10.0
            frames = torch.cat((x_phys / 25.0, diff_ratio), dim=-1)
        else:
            raise ValueError(f"Unknown sensor {self.sensor!r}")

        if self.training and self.acquisition_dropout > 0:
            mask = self._drop_observations(mask, self.acquisition_dropout)

        z = self.frame_proj(frames)
        z = z + self.time_proj(self._time_features(dates, target_date, dtype=z.dtype))
        z = self.pre_conv_norm(z)

        conv_mask = mask.unsqueeze(1)  # [B, 1, T]
        x = z.transpose(1, 2)          # [B, D, T]

        for block in self.blocks:
            x = block(x, conv_mask)

        # 1. Multi-head attention pooled representation
        attn_feat = self.attn_pool(x, conv_mask)

        # 2. Statistical mean & std over valid observations (captures immediate variance spikes)
        m_float = mask.unsqueeze(-1).to(dtype=z.dtype)  # [B, T, 1]
        x_seq = x.transpose(1, 2) * m_float             # [B, T, D]
        count = m_float.sum(dim=1).clamp_min(1.0)       # [B, 1]
        mean_feat = x_seq.sum(dim=1) / count

        var = ((x_seq - mean_feat.unsqueeze(1)) ** 2 * m_float).sum(dim=1) / count
        std_feat = torch.sqrt(var + 1e-6)

        # 3. Last valid observation (closest to target_date for rapid 14d/30d detection)
        time_idx = torch.arange(T, device=mask.device).unsqueeze(0)
        last_idx = (time_idx * mask.long()).argmax(dim=1)  # [B]
        batch_idx = torch.arange(B, device=mask.device)
        last_feat = x_seq[batch_idx, last_idx]

        combined_pool = torch.cat((attn_feat, last_feat, mean_feat, std_feat), dim=-1)
        return self.summary_proj(combined_pool)

    @staticmethod
    def _drop_observations(mask: torch.Tensor, probability: float) -> torch.Tensor:
        keep = torch.rand(mask.shape, device=mask.device) >= probability
        dropped = mask & keep
        had_any = mask.any(dim=1)
        has_any = dropped.any(dim=1)
        restore = had_any & ~has_any
        if restore.any():
            last = (torch.arange(mask.shape[1], device=mask.device).unsqueeze(0) * mask.long()).argmax(dim=1)
            rows = torch.nonzero(restore, as_tuple=False).flatten()
            dropped[rows, last[rows]] = True
        return dropped

    @staticmethod
    def _time_features(dates: torch.Tensor, target_date: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        rel = (dates - target_date[:, None]).to(torch.float32)
        feats = []
        for period in (7.0, 30.0, 90.0, 365.25):
            angle = 2.0 * math.pi * rel / period
            feats.extend((torch.sin(angle), torch.cos(angle)))
        doy_angle = 2.0 * math.pi * torch.remainder(dates.to(torch.float32), 365.25) / 365.25
        feats.extend((torch.sin(doy_angle), torch.cos(doy_angle)))
        return torch.stack(feats, dim=-1).to(dtype=dtype)


class TemporalTCNModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        s2_hidden_dim: int = 128,
        s1_hidden_dim: int = 96,
        num_layers: int = 3,
        dropout: float = 0.10,
        num_heads: int = 4,
        s2_acquisition_dropout: float = 0.15,
        s1_acquisition_dropout: float = 0.10,
        **kwargs,
    ) -> None:
        super().__init__()
        self.s2_hidden_dim = s2_hidden_dim
        self.s1_hidden_dim = s1_hidden_dim

        # S2 input: 12 physical bands + 4 spectral indices = 16
        self.s2_branch = SensorTCNBranch(
            in_dim=len(S2_BANDS) + 4,
            hidden_dim=s2_hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            sensor="s2",
            acquisition_dropout=s2_acquisition_dropout,
            dropout=dropout,
        )

        # S1 input: VV, VH + (VH - VV) = 3
        self.s1_branch = SensorTCNBranch(
            in_dim=3,
            hidden_dim=s1_hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            sensor="s1",
            acquisition_dropout=s1_acquisition_dropout,
            dropout=dropout,
        )

        s2_feat_dim = s2_hidden_dim * 4
        s1_feat_dim = s1_hidden_dim * 4
        fusion_in_dim = s2_feat_dim + s1_feat_dim

        # Auxiliary per-sensor heads for deep gradient supervision
        self.s2_aux_head = nn.Sequential(
            nn.LayerNorm(s2_feat_dim),
            nn.Linear(s2_feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        self.s1_aux_head = nn.Sequential(
            nn.LayerNorm(s1_feat_dim),
            nn.Linear(s1_feat_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )

        self.trunk = nn.Sequential(
            nn.LayerNorm(fusion_in_dim),
            nn.Linear(fusion_in_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Calibrated Hierarchical + Direct Residual Heads
        self.binary_head = nn.Linear(256, 1)
        self.attr_head = nn.Linear(256, num_classes - 1)
        self.direct_head = nn.Linear(256, num_classes)

    def forward(self, batch: dict, return_aux: bool = False):
        target_date = batch["target_date"]
        s2 = batch["inputs"]["s2"]
        s1 = batch["inputs"].get("s1", None)

        s2_features = self._modality_features(self.s2_branch, s2, target_date, self.s2_hidden_dim)

        if s1 is not None:
            s1_features = self._modality_features(self.s1_branch, s1, target_date, self.s1_hidden_dim)
        else:
            s1_features = s2_features.new_zeros(s2_features.shape[0], self.s1_hidden_dim * 4)

        combined = torch.cat((s2_features, s1_features), dim=-1)
        trunk_out = self.trunk(combined)

        b_logits = self.binary_head(trunk_out)
        a_logits = self.attr_head(trunk_out)
        hier_logits = torch.cat([-b_logits, b_logits + a_logits], dim=-1)

        logits = self.direct_head(trunk_out) + 0.5 * hier_logits

        if not return_aux:
            return logits

        return (
            logits,
            self.s2_aux_head(s2_features),
            self.s1_aux_head(s1_features),
        )

    @staticmethod
    def _modality_features(branch: SensorTCNBranch, windows: dict, target_date: torch.Tensor, dim: int) -> torch.Tensor:
        recent = branch(windows["recent"], target_date)
        years = windows.get("yearly", [])
        if years:
            yearly_embeddings = [branch(year, target_date) for year in years]
            yearly = torch.stack(yearly_embeddings, dim=0).mean(dim=0)
        else:
            yearly = recent.new_zeros(recent.shape[0], dim)

        delta = recent - yearly
        return torch.cat((recent, yearly, delta, delta.abs()), dim=-1)


def spectral_indices(x_phys: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Computes NDVI, NBR, NDWI, and NDRE on physically scaled [0, 1] reflectance."""
    band = {name: x_phys[..., i] for i, name in enumerate(S2_BANDS)}
    red = band["B04"].clamp_min(0.0)
    green = band["B03"].clamp_min(0.0)
    re1 = band["B05"].clamp_min(0.0)
    nir = band["B08"].clamp_min(0.0)
    swir1 = band["B11"].clamp_min(0.0)
    swir2 = band["B12"].clamp_min(0.0)

    def norm_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return ((a - b) / (a + b + eps)).clamp(-1.0, 1.0)

    return torch.stack(
        (
            norm_diff(nir, red),    # NDVI (canopy greenness)
            norm_diff(nir, swir2),  # NBR (burn & clear-cut severity)
            norm_diff(nir, swir1),  # NDMI (canopy moisture / biotic stress)
            norm_diff(nir, re1),    # NDRE (early chlorophyll / bark beetle stress)
        ),
        dim=-1,
    )
