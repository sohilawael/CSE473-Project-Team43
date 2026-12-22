"""Compact ResNet-18-style classifier built from scratch for 64x64x3 RGB images.

Architecture (default channels = [32, 64, 128, 256], blocks = [2, 2, 2, 2]):
  - Input:   (B, 3, 64, 64) in [0, 1], optionally normalised via TRAIN-fitted buffers
  - Stem:    3x3 Conv(3 -> 32, stride=1, pad=1, bias=False) + BN + ReLU  -> 64x64x32
  - Stage 1: 2 BasicBlocks (32  -> 32,  stride=1)                        -> 64x64x32
  - Stage 2: 2 BasicBlocks (32  -> 64,  stride=2 on first block)         -> 32x32x64
  - Stage 3: 2 BasicBlocks (64  -> 128, stride=2 on first block)         -> 16x16x128
  - Stage 4: 2 BasicBlocks (128 -> 256, stride=2 on first block)         -> 8x8x256
  - Head:    Global Average Pooling -> Dropout -> Linear(256 -> 10)      -> (B, 10)

Total learnable parameters (default): 2,797,610 (~2.80M).
All weights are randomly initialised (Kaiming normal); no pretrained weights are used.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """Standard ResNet basic residual block (two 3x3 convs + BN + ReLU + skip)."""

    expansion: int = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class ResNet64(nn.Module):
    """Compact from-scratch ResNet-18 tailored for 64x64 RGB classification."""

    def __init__(
        self,
        num_classes: int = 10,
        channels: Sequence[int] = (32, 64, 128, 256),
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        dropout: float = 0.0,
        input_mean: Optional[Sequence[float]] = None,
        input_std: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        if len(channels) != 4 or len(blocks_per_stage) != 4:
            raise ValueError("channels and blocks_per_stage must each have length 4.")

        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)
        self.blocks_per_stage = tuple(int(b) for b in blocks_per_stage)
        self.dropout_p = float(dropout)

        # Normalization buffers fitted strictly on TRAIN (defaults to identity [0, 1])
        mean = [0.0, 0.0, 0.0] if input_mean is None else [float(v) for v in input_mean]
        std = [1.0, 1.0, 1.0] if input_std is None else [float(v) for v in input_std]
        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

        # 3x3 stride-1 stem (preserves full 64x64 spatial resolution; no 7x7/maxpool)
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU(inplace=True),
        )

        # 4 residual stages: 64x64 -> 32x32 -> 16x16 -> 8x8
        self.stage1 = self._make_stage(self.channels[0], self.channels[0], self.blocks_per_stage[0], stride=1)
        self.stage2 = self._make_stage(self.channels[0], self.channels[1], self.blocks_per_stage[1], stride=2)
        self.stage3 = self._make_stage(self.channels[1], self.channels[2], self.blocks_per_stage[2], stride=2)
        self.stage4 = self._make_stage(self.channels[2], self.channels[3], self.blocks_per_stage[3], stride=2)

        # Global Average Pooling + linear classification head
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        self.fc = nn.Linear(self.channels[3], self.num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers: List[nn.Module] = [BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """Kaiming normal random initialisation (He et al., 2015)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def set_input_stats(self, mean: Sequence[float], std: Sequence[float]) -> None:
        """Set TRAIN-fitted channel normalisation statistics (stored in state_dict)."""
        mean_t = torch.tensor([float(v) for v in mean], dtype=torch.float32, device=self.input_mean.device)
        std_t = torch.tensor([float(v) for v in std], dtype=torch.float32, device=self.input_std.device)
        self.input_mean.copy_(mean_t.view(1, 3, 1, 1))
        self.input_std.copy_(std_t.view(1, 3, 1, 1))

    def get_model_kwargs(self) -> Dict[str, object]:
        """Return JSON-serialisable constructor kwargs for checkpoint reconstruction."""
        return {
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "blocks_per_stage": list(self.blocks_per_stage),
            "dropout": self.dropout_p,
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.input_mean) / self.input_std
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.flatten(self.gap(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.fc(self.dropout(feats))


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def summarize_resnet(
    model: ResNet64,
    input_size: Tuple[int, int, int, int] = (1, 3, 64, 64),
) -> Tuple[List[Dict[str, object]], str]:
    """Generate a block-by-block shape and parameter summary for reporting/diagrams.

    Returns:
        rows: list of dicts with keys [layer, details, input_shape, output_shape, params]
        markdown_table: formatted Markdown table string
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    x = torch.zeros(input_size, dtype=torch.float32, device=device)

    rows: List[Dict[str, object]] = []

    def _fmt(t: torch.Tensor) -> str:
        # Format as C x H x W (or C for 2D) omitting batch dim for clean report diagrams
        dims = list(t.shape[1:])
        return "x".join(str(d) for d in dims)

    # Normalisation buffer step
    x_norm = (x - model.input_mean) / model.input_std
    rows.append(
        {
            "layer": "InputNorm",
            "details": "Per-channel (x - mu_train) / sigma_train",
            "input_shape": _fmt(x),
            "output_shape": _fmt(x_norm),
            "params": 0,
        }
    )

    # Stem
    x_out = model.stem(x_norm)
    rows.append(
        {
            "layer": "Stem",
            "details": f"Conv3x3(3->{model.channels[0]}, s=1) + BN + ReLU",
            "input_shape": _fmt(x_norm),
            "output_shape": _fmt(x_out),
            "params": count_parameters(model.stem, trainable_only=False),
        }
    )
    cur = x_out

    # Stages 1..4 (each BasicBlock)
    stages = [
        ("Stage 1", model.stage1),
        ("Stage 2", model.stage2),
        ("Stage 3", model.stage3),
        ("Stage 4", model.stage4),
    ]
    for stage_name, stage in stages:
        for idx, block in enumerate(stage):
            nxt = block(cur)
            in_c = block.conv1.in_channels
            out_c = block.conv2.out_channels
            stride = block.conv1.stride[0]
            skip = "1x1 s=2 + BN" if not isinstance(block.shortcut, nn.Identity) else "Identity"
            rows.append(
                {
                    "layer": f"{stage_name} / Block {idx + 1}",
                    "details": f"2x[Conv3x3({in_c}->{out_c}, s={stride}/1)+BN] + {skip}",
                    "input_shape": _fmt(cur),
                    "output_shape": _fmt(nxt),
                    "params": count_parameters(block, trainable_only=False),
                }
            )
            cur = nxt

    # GAP + Flatten
    pooled = model.flatten(model.gap(cur))
    rows.append(
        {
            "layer": "GlobalAvgPool",
            "details": "AdaptiveAvgPool2d(1x1) + Flatten",
            "input_shape": _fmt(cur),
            "output_shape": _fmt(pooled),
            "params": 0,
        }
    )

    # Optional Dropout
    if model.dropout_p > 0.0:
        dropped = model.dropout(pooled)
        rows.append(
            {
                "layer": "Dropout",
                "details": f"p={model.dropout_p}",
                "input_shape": _fmt(pooled),
                "output_shape": _fmt(dropped),
                "params": 0,
            }
        )
        head_in = dropped
    else:
        head_in = pooled

    # Linear classifier head
    logits = model.fc(head_in)
    rows.append(
        {
            "layer": "Classifier (FC)",
            "details": f"Linear({model.channels[3]}->{model.num_classes})",
            "input_shape": _fmt(head_in),
            "output_shape": _fmt(logits),
            "params": count_parameters(model.fc, trainable_only=False),
        }
    )

    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)

    lines = [
        "| Layer / Block | Operation | Input (C×H×W) | Output (C×H×W) | Parameters |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['layer']} | {r['details']} | `{r['input_shape']}` | `{r['output_shape']}` | {r['params']:,} |"
        )
    lines.append(
        f"| **Total** | **From scratch (Kaiming init, all trainable)** | `3x64x64` | `{model.num_classes}` | **{total_params:,}** ({trainable_params:,} trainable) |"
    )
    markdown_table = "\n".join(lines)

    if was_training:
        model.train()
    return rows, markdown_table


if __name__ == "__main__":
    m = ResNet64()
    _, table = summarize_resnet(m)
    print(table)
