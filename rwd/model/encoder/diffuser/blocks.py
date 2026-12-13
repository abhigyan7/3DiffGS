import torch
import torch.nn as nn
from einops import rearrange
from jaxtyping import Float

from .dit import TimestepEmbedder


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(
        -1
    )


def make_fusion_block(features, use_bn, use_ln, dpt_time, resolution):
    return FeatureFusionBlock_custom(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
        dpt_time=dpt_time,
        ln=use_ln,
        resolution=resolution,
    )


class ResidualFusionBlock(nn.Module):
    def __init__(self, dino_dim=256, dit_dim=784, out_dim=256):
        super().__init__()

        # readout projector
        self.dino_projector = nn.Sequential(
            nn.Linear(dino_dim * 2, dino_dim), nn.GELU()
        )

        # (dino + transformer) -> out_dim
        self.compressor = nn.Sequential(
            nn.Conv2d(dino_dim + dit_dim, out_dim, kernel_size=1, bias=False),
            nn.GroupNorm(32, out_dim),
            nn.GELU(),
        )

        # dino -> out_dim
        self.residual_proj = nn.Conv2d(dino_dim, out_dim, kernel_size=1, bias=False)

    def forward(
        self,
        dino_tokens: Float[torch.Tensor, "B HW dino_feat_dim"],
        dit_tokens: Float[torch.Tensor, "B dit_feat_dim H W"],
    ):
        B, N_plus_1, _ = dino_tokens.shape
        grid_size = int((N_plus_1 - 1) ** 0.5)  # 16

        assert (N_plus_1 - 1) == grid_size * grid_size

        cls_t = dino_tokens[:, 0:1, :]  # [B, 1, 256]
        patch_t = dino_tokens[:, 1:, :]  # [B, 256, 256]

        cls_ext = cls_t.expand(-1, patch_t.size(1), -1)
        dino_fused: torch.Tensor = self.dino_projector(
            torch.cat([patch_t, cls_ext], dim=-1)
        )

        dino_map = rearrange(
            dino_fused, "b (h w) c -> b c h w", h=grid_size, w=grid_size
        )

        combined = torch.cat([dino_map, dit_tokens], dim=1)
        compressed = self.compressor(combined)

        return compressed + self.residual_proj(dino_map)


class ResidualConvUnit_custom(nn.Module):
    """Residual convolution module."""

    def __init__(self, features, activation, bn, ln, dpt_time=False, resolution=16):
        """Init.

        Args:
            features (int): number of features
        """
        super().__init__()

        self.bn = bn
        self.ln = ln

        self.groups = 1

        self.conv1 = nn.Conv2d(
            features,
            features,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=not self.bn,
            groups=self.groups,
        )

        self.conv2 = nn.Conv2d(
            features,
            features,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=not self.bn,
            groups=self.groups,
        )

        nn.init.kaiming_uniform_(self.conv1.weight)
        nn.init.kaiming_uniform_(self.conv2.weight)

        if self.bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)

        if self.ln:
            self.bn1 = nn.LayerNorm((features, resolution, resolution))
            self.bn2 = nn.LayerNorm((features, resolution, resolution))

        self.activation = activation

        if dpt_time:
            self.t_embedder = TimestepEmbedder(hidden_size=features)
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(features, 3 * features, bias=True)
            )

    def forward(self, x, t=None):
        """Forward pass.

        Args:
            x (tensor): input

        Returns:
            tensor: output
        """
        if t is not None:
            # Embed timestamp & calculate shift parameters
            t = self.t_embedder(t)  # (B*N)
            shift, scale, gate = self.adaLN_modulation(t).chunk(3, dim=1)  # (B * N, T)

            # Shift & scale x
            x = modulate(x, shift, scale)  # (B * N, T, H, W)

        out = self.activation(x)
        out = self.conv1(out)
        if self.bn or self.ln:
            out = self.bn1(out)

        out = self.activation(out)
        out = self.conv2(out)
        if self.bn or self.ln:
            out = self.bn2(out)

        if self.groups > 1:
            out = self.conv_merge(out)

        if t is not None:
            out = gate.unsqueeze(-1).unsqueeze(-1) * out

        return out + x


class FeatureFusionBlock_custom(nn.Module):
    """Feature fusion block."""

    def __init__(
        self,
        features,
        activation,
        deconv=False,
        bn=False,
        ln=False,
        expand=False,
        align_corners=True,
        dpt_time=False,
        resolution=16,
    ):
        """Init.

        Args:
            features (int): number of features
        """
        super(FeatureFusionBlock_custom, self).__init__()

        self.deconv = deconv
        self.align_corners = align_corners

        self.groups = 1

        self.expand = expand
        out_features = features
        if self.expand:
            out_features = features // 2

        self.out_conv = nn.Conv2d(
            features,
            out_features,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
            groups=1,
        )

        nn.init.kaiming_uniform_(self.out_conv.weight)

        # The second block sees time
        self.resConfUnit1 = ResidualConvUnit_custom(
            features, activation, bn=bn, ln=ln, dpt_time=False, resolution=resolution
        )
        self.resConfUnit2 = ResidualConvUnit_custom(
            features, activation, bn=bn, ln=ln, dpt_time=dpt_time, resolution=resolution
        )

    def forward(self, input, activation=None, t=None):
        """Forward pass.

        Returns:
            tensor: output
        """
        output = input

        if activation is not None:
            res = self.resConfUnit1(activation)

            output += res

        output = self.resConfUnit2(output, t)

        output = torch.nn.functional.interpolate(
            output.float(),
            scale_factor=2,
            mode="bilinear",
            align_corners=self.align_corners,
        )

        output = self.out_conv(output)

        return output
