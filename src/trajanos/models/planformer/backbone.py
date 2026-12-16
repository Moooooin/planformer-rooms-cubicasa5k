"""Pretrained backbone (BACKBONE), high-resolution CNN stem, multi-scale fusion, global context."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.ops import roi_align

from trajanos.core.errors import InvalidInput
from trajanos.models.planformer.config import (
    BACKBONE,
    BACKBONE_TAPS,
    DINOV3_ARCH,
    DINOV3_HUB,
    FPN_DIMS,
    PATCH,
    PIXEL_MEAN,
    PIXEL_STD,
    STEM_DIMS,
    STEM_LATERALS,
)


class ConvNeXtTaps(nn.Module):
    """torchvision ConvNeXt up to stage 3 behind the DINOv3 interface (blocks, norm, layer maps)."""

    def __init__(self, convnext):
        """Layers up to stride 16, the 9 stage-3 blocks and the pretrained norm before stage 4."""
        super().__init__()
        self.stem = convnext.features[:5]  # Patchify, stage 1, down, stage 2, down -> stride 16
        self.blocks = convnext.features[5]  # Stage 3: 9 CNBlocks with 384 channels
        self.norm = convnext.features[6][0]  # LayerNorm2d of the stride-32 downsampling

    def get_intermediate_layers(self, x, n, reshape=True, return_class_token=True, norm=True):
        """(map [N, 384, H / 16, W / 16], mean of the map) per block in n, like the DINOv3 call."""
        x = self.stem(x)
        out = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in n:
                y = self.norm(x) if norm else x
                out.append((y, y.mean(dim=(2, 3))))
        return tuple(out)


class DINOv3Taps(nn.Module):
    """Hugging Face DINOv3 ViT parts with the get_intermediate_layers call of the official code."""

    def __init__(self, vit):
        """Patch and register embeddings, RoPE, blocks and final norm of a DINOv3ViTModel."""
        super().__init__()
        self.embeddings = vit.embeddings
        self.rope = vit.rotary_emb
        self.blocks = vit.model.layer
        self.norm = vit.norm
        self.prefix = 1 + vit.config.num_register_tokens  # Class token, then the register tokens

    def get_intermediate_layers(self, x, n, reshape=True, return_class_token=True, norm=True):
        """(map [N, C, H / 16, W / 16], class token [N, C]) per block in n, as the official call."""
        h, w = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        tokens = self.embeddings(x)  # [N, prefix + h w, C]
        position = self.rope(x)  # Patch-centre RoPE of this size (jittered only in train mode)
        out = []
        for i, block in enumerate(self.blocks):
            tokens = block(tokens, position_embeddings=position)
            if i in n:
                y = self.norm(tokens) if norm else tokens
                maps = y[:, self.prefix:].transpose(1, 2).reshape(len(x), -1, h, w)
                out.append((maps, y[:, 0]))
        return tuple(out)


def dinov3(name, pretrained=True):
    """DINOv3ViTModel of name: Hub weights at the pinned revision, all keys used, or untrained."""
    from transformers import DINOv3ViTConfig, DINOv3ViTModel  # Only the DINOv3 branches need it

    if not pretrained:  # Weights follow from a checkpoint (inference, tests)
        return DINOv3ViTModel(DINOv3ViTConfig(**DINOV3_ARCH[name]))
    repo, revision = DINOV3_HUB[name]
    vit, info = DINOv3ViTModel.from_pretrained(repo, revision=revision, dtype=torch.float32,
                                               output_loading_info=True)
    wrong = {k: getattr(vit.config, k) for k, v in DINOV3_ARCH[name].items()
             if getattr(vit.config, k) != v}
    if wrong or any(info.values()):
        raise InvalidInput(f"{repo}@{revision[:12]} is not the {name} of DINOV3_ARCH: config "
                           f"{wrong}, loading {({k: v for k, v in info.items() if v})}")
    return vit


class Backbone(nn.Module):
    """Pretrained backbone giving its BACKBONE_TAPS block outputs as [N, C, H / 16, W / 16] maps."""

    def __init__(self, vit=None, name=BACKBONE, pretrained=True):
        """DINOv3 (Hub) or ConvNeXt-T (torchvision) behind one interface; vit: a ready module."""
        super().__init__()
        if vit is not None:
            self.vit = vit
        elif name in DINOV3_HUB:
            self.vit = DINOv3Taps(dinov3(name, pretrained))
        elif name == "convnext_tiny":
            weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            self.vit = ConvNeXtTaps(convnext_tiny(weights=weights))
        self.taps = BACKBONE_TAPS[name]
        self.register_buffer("mean", torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(PIXEL_STD).view(1, 3, 1, 1))

    def forward(self, x):
        """Layer maps (list of [N, C, H / 16, W / 16]) and pooled token [N, C] of x [N, 1, H, W]."""
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std  # Grey -> RGB without a copy
        out = self.vit.get_intermediate_layers(  # H, W multiples of PATCH; RoPE takes any size
            x, n=self.taps, reshape=True, return_class_token=True, norm=True
        )
        return [o[0] for o in out], out[-1][1]


def set_trainable(model, parts):
    """Freeze everything, then unfreeze the named parts; frozen modules stay in eval mode."""
    model.requires_grad_(False)
    for part in parts:
        module = getattr(model, part)
        if module is not None:  # None: no backbone ("none") or a head that is not built
            module.requires_grad_(True)

    # Modes: frozen modules eval; the backbone always eval (no RoPE jitter, no drop path), so its
    # features match the feature cache while its top blocks still get gradients
    model.train()
    for module in model.modules():
        params = list(module.parameters())
        if params and not any(p.requires_grad for p in params):
            module.eval()
    if model.backbone is not None:
        model.backbone.eval()
    return [p for p in model.parameters() if p.requires_grad]


def conv_norm(in_dim, out_dim, kernel, stride=1):
    """Conv2d without bias + GroupNorm of 8 channels per group (32 groups at 256, 16 at 128)."""
    return nn.Sequential(
        nn.Conv2d(in_dim, out_dim, kernel, stride, kernel // 2, bias=False),
        nn.GroupNorm(out_dim // 8, out_dim),
    )


class ResBlock(nn.Module):
    """Two 3x3 convs with GroupNorm(8) and a residual connection that starts as identity."""

    def __init__(self, dim):
        """Residual branch conv-GN-GELU-conv-GN, last GroupNorm weight zero."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
        )
        nn.init.zeros_(self.body[-1].weight)

    def forward(self, x):
        """GELU(x + body(x)), same shape as x."""
        return F.gelu(x + self.body(x))


class CNNStem(nn.Module):
    """Thin-line path at strides 2, 4, 8 on the grey view (lines of 1-3 px vanish at stride 16)."""

    def __init__(self):
        """Conv layers sized by STEM_DIMS."""
        super().__init__()
        d2, d4, d8 = STEM_DIMS
        self.s2 = nn.Sequential(nn.Conv2d(1, d2, 3, 2, 1), nn.GroupNorm(8, d2), nn.GELU())
        self.s4 = nn.Sequential(
            nn.Conv2d(d2, d4, 3, 2, 1), nn.GroupNorm(8, d4), nn.GELU(), ResBlock(d4), ResBlock(d4)
        )
        self.s8 = nn.Sequential(
            nn.Conv2d(d4, d8, 3, 2, 1), nn.GroupNorm(8, d8), nn.GELU(), ResBlock(d8), ResBlock(d8)
        )

    def forward(self, x):
        """Maps at strides 2, 4 and 8: [N, STEM_DIMS[0], H / 2, W / 2], [N, STEM_DIMS[1], ...]."""
        s2 = self.s2(x)  # Unnormalised grey view in [0, 1], 1 channel
        s4 = self.s4(s2)
        return s2, s4, self.s8(s4)


class Fusion(nn.Module):
    """FPN over backbone maps and stem maps, plus global-view context for detail views."""

    def __init__(self, backbone_dim):
        """Mix to P16 (backbone_dim: concatenated map channels, 0 = no backbone) and FPN convs."""
        super().__init__()
        d4, d8, d16, d32 = FPN_DIMS
        if backbone_dim:
            self.mix = conv_norm(backbone_dim, d16, 1)
        else:
            self.mix = conv_norm(STEM_DIMS[2], d16, 3, stride=2)  # "none": P16 from the stem alone
        self.view_embed = nn.Embedding(2, d16)
        self.ctx = nn.Conv2d(d16, d16, 1)
        nn.init.zeros_(self.ctx.weight)  # Training starts as without context
        nn.init.zeros_(self.ctx.bias)
        self.down32 = conv_norm(d16, d32, 3, stride=2)
        self.up16 = nn.Conv2d(d16, d8, 1)
        self.lat8 = nn.Conv2d(STEM_DIMS[2], d8, 1)
        self.smooth8 = conv_norm(d8, d8, 3)
        self.up8 = nn.Conv2d(d8, d4, 1)
        self.lat4 = nn.Conv2d(STEM_DIMS[1], d4, 1)
        self.smooth4 = conv_norm(d4, d4, 3)

    def forward(self, maps, stem, view, box, rot, sheet, scale):
        """Pyramid [P4, P8, P16, P32] of all views; detail views get their global view's context."""
        _, s4, s8 = stem
        x16 = torch.cat(maps, dim=1) if maps else s8
        p16 = self.mix(x16) + self.view_embed(view)[:, :, None, None]  # [N, 256, S / 16, S / 16]

        # Global context: every row samples the P16 of its sheet's global view at its own box
        same = (sheet[:, None] == sheet[None, :]) & (view == 0)[None, :]  # [N, N]
        src = same.int().argmax(dim=1)  # [N] global row of each view's sheet
        rois = torch.cat([src[:, None].to(box.dtype), box / scale[src, None]], dim=1)  # Global px
        c = roi_align(p16.float(), rois, p16.shape[-2:], spatial_scale=1 / PATCH, aligned=True)
        k = rot[:, None, None, None]  # Crops turn like their view (np.rot90), global views never
        c = sum(torch.where(k == i, c.rot90(i, dims=(2, 3)), 0) for i in range(4))
        use = (view == 1) & same.any(dim=1)  # Detail rows whose global view is in the batch
        p16 = p16 + use[:, None, None, None] * self.ctx(c)

        # Top-down with the stem laterals (size= instead of a factor of 2 keeps odd sizes aligned)
        p32 = self.down32(p16)  # [N, 256, S / 32, S / 32]
        lat8, lat4 = (self.lat8(s8), self.lat4(s4)) if STEM_LATERALS else (0, 0)
        p8 = self.smooth8(F.interpolate(self.up16(p16), size=s8.shape[-2:]) + lat8)
        p4 = self.smooth4(F.interpolate(self.up8(p8), size=s4.shape[-2:]) + lat4)
        return [p4, p8, p16, p32]
