# content adapted from CLIP's official github: openai/CLIP

import re
from collections import OrderedDict
from typing import Tuple, Union, Dict, List, Tuple as _Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .loralib import layers as lora

# =========================
# ======== Blocks =========
# =========================


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()

        # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu3 = nn.ReLU(inplace=True)

        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
            self.downsample = nn.Sequential(
                OrderedDict(
                    [
                        ("-1", nn.AvgPool2d(stride)),
                        (
                            "0",
                            nn.Conv2d(
                                inplanes,
                                planes * self.expansion,
                                1,
                                stride=1,
                                bias=False,
                            ),
                        ),
                        ("1", nn.BatchNorm2d(planes * self.expansion)),
                    ]
                )
            )

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu3(out)
        return out


class AttentionPool2d(nn.Module):
    def __init__(
        self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            torch.randn(spacial_dim**2 + 1, embed_dim) / embed_dim**0.5
        )
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.flatten(start_dim=2).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1],
            key=x,
            value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat(
                [self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]
            ),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False,
        )
        return x.squeeze(0)


class ModifiedResNet(nn.Module):
    """
    A ResNet class that is similar to torchvision's but contains the following changes:
    - There are now 3 "stem" convolutions as opposed to 1, with an average pool instead of a max pool.
    - Performs anti-aliasing strided convolutions, where an avgpool is prepended to convolutions with stride > 1
    - The final pooling layer is a QKV attention instead of an average pool
    """

    def __init__(self, layers, output_dim, heads, input_resolution=224, width=64):
        super().__init__()
        self.output_dim = output_dim
        self.input_resolution = input_resolution

        # the 3-layer stem
        self.conv1 = nn.Conv2d(
            3, width // 2, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            width // 2, width // 2, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.relu3 = nn.ReLU(inplace=True)
        self.avgpool = nn.AvgPool2d(2)

        # residual layers
        self._inplanes = width  # this is a *mutable* variable used during construction
        self.layer1 = self._make_layer(width, layers[0])
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)

        embed_dim = width * 32  # the ResNet feature dimension
        self.attnpool = AttentionPool2d(
            input_resolution // 32, embed_dim, heads, output_dim
        )

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]

        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        def stem(x):
            x = self.relu1(self.bn1(self.conv1(x)))
            x = self.relu2(self.bn2(self.conv2(x)))
            x = self.relu3(self.bn3(self.conv3(x)))
            x = self.avgpool(x)
            return x

        x = x.type(self.conv1.weight.dtype)
        x = stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attnpool(x)

        return x


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


def _make_activation(use_gelu: bool = False) -> nn.Module:
    return nn.GELU() if use_gelu else QuickGELU()


class ResidualAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        attn_mask: torch.Tensor = None,
        use_gelu: bool = False,
    ):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, d_model * 4)),
                    ("gelu", _make_activation(use_gelu)),
                    ("c_proj", nn.Linear(d_model * 4, d_model)),
                ]
            )
        )
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = (
            self.attn_mask.to(dtype=x.dtype, device=x.device)
            if self.attn_mask is not None
            else None
        )
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ===== LoRA version of ResidualAttentionBlock (KV LoRA + optional MLP LoRA + optional adapter) =====
class LoRAResidualAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        attn_mask: torch.Tensor = None,
        r: int = 4,
        only_kv: bool = False,
        mlp_lora: bool = False,
        qkv_lora: bool = False,
        attn_lora_enabled: bool = True,
        add_adapter: bool = False,
        use_gelu: bool = False,
    ):
        super().__init__()

        # Attention block with optional K/V-only LoRA.
        self.attn = lora.MultiheadAttention(
            d_model,
            n_head,
            r=r,
            only_kv=only_kv,
            mlp=False,
            qkv_lora=qkv_lora,
        )
        self.attn.loda_enabled = bool(attn_lora_enabled)

        # MLP LoRA is controlled independently from the attention K/V setting.
        if mlp_lora:
            self.mlp = nn.Sequential(
                OrderedDict(
                    [
                        ("c_fc", lora.Linear(d_model, d_model * 4, r=r)),
                        ("gelu", _make_activation(use_gelu)),
                        ("c_proj", lora.Linear(d_model * 4, d_model, r=r)),
                    ]
                )
            )
        else:
            self.mlp = nn.Sequential(
                OrderedDict(
                    [
                        ("c_fc", nn.Linear(d_model, d_model * 4)),
                        ("gelu", _make_activation(use_gelu)),
                        ("c_proj", nn.Linear(d_model * 4, d_model)),
                    ]
                )
            )

        # Optional adapter branch, initialized as a residual bypass.
        self.add_adapter = add_adapter
        if self.add_adapter:
            self.adapter_mlp = nn.Sequential(
                OrderedDict(
                    [
                        ("c_fc", nn.Linear(d_model, r, bias=False)),
                        ("gelu", _make_activation(use_gelu)),
                        ("c_proj", nn.Linear(r, d_model, bias=False)),
                    ]
                )
            )
            nn.init.zeros_(self.adapter_mlp.c_proj.weight)

        self.mlp_lora = mlp_lora
        self.ln_1 = LayerNorm(d_model)
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = (
            self.attn_mask.to(dtype=x.dtype, device=x.device)
            if self.attn_mask is not None
            else None
        )
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        if self.add_adapter:
            x = x + self.adapter_mlp(self.ln_2(x)) + self.mlp(self.ln_2(x))
        else:
            x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        attn_mask: torch.Tensor = None,
        use_gelu: bool = False,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(
            *[
                ResidualAttentionBlock(width, heads, attn_mask, use_gelu=use_gelu)
                for _ in range(layers)
            ]
        )

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


# ===== LoRA version of Transformer =====
class LoRATransformer(nn.Module):
    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        attn_mask: torch.Tensor = None,
        r: int = 4,
        only_kv: bool = False,
        mlp_lora: bool = False,
        qkv_lora: bool = False,
        attn_lora_enabled: bool = True,
        add_adapter: bool = False,
        use_gelu: bool = False,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(
            *[
                LoRAResidualAttentionBlock(
                    width,
                    heads,
                    attn_mask,
                    r=r,
                    only_kv=only_kv,
                    mlp_lora=mlp_lora,
                    qkv_lora=qkv_lora,
                    attn_lora_enabled=attn_lora_enabled,
                    add_adapter=add_adapter,
                    use_gelu=use_gelu,
                )
                for _ in range(layers)
            ]
        )

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        input_resolution: int,
        patch_size: int,
        width: int,
        layers: int,
        heads: int,
        output_dim: int,
        use_gelu: bool = False,
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=width,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )

        scale = width**-0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width)
        )
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads, use_gelu=use_gelu)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat(
            [
                self.class_embedding.to(x.dtype)
                + torch.zeros(
                    x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                ),
                x,
            ],
            dim=1,
        )  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_post(x[:, 0, :])

        if self.proj is not None:
            x = x @ self.proj

        return x


class LoRAVisionTransformer(nn.Module):
    def __init__(
        self,
        input_resolution: int,
        patch_size: int,
        width: int,
        layers: int,
        heads: int,
        output_dim: int,
        r: int,
        bridge_r: int = 0,
        bridge_full_tune: bool = False,
        only_kv: bool = False,
        mlp_lora: bool = False,
        qkv_lora: bool = False,
        attn_lora_enabled: bool = True,
        add_adapter: bool = False,
        use_gelu: bool = False,
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        # The visual patch-embedding convolution is not LoRA-adapted.
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=width,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )

        scale = width**-0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width)
        )
        self.ln_pre = LayerNorm(width)

        self.transformer = LoRATransformer(
            width,
            layers,
            heads,
            only_kv=only_kv,
            r=r,
            mlp_lora=mlp_lora,
            qkv_lora=qkv_lora,
            attn_lora_enabled=attn_lora_enabled,
            add_adapter=add_adapter,
            use_gelu=use_gelu,
        )

        self.ln_post = LayerNorm(width)
        if bridge_full_tune:
            self.proj = nn.Parameter(scale * torch.randn(width, output_dim))
        elif bridge_r > 0:
            self.proj = lora.Linear(
                width,
                output_dim,
                r=bridge_r,
                bias=False,
                merge_weights=False,
            )
        else:
            self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat(
            [
                self.class_embedding.to(x.dtype)
                + torch.zeros(
                    x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                ),
                x,
            ],
            dim=1,
        )  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_post(x[:, 0, :])

        if self.proj is not None:
            if isinstance(self.proj, nn.Module):
                x = self.proj(x)
            else:
                x = x @ self.proj

        return x


# =========================
# ========= CLIP ==========
# =========================


class CLIP(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        # vision
        image_resolution: int,
        vision_layers: Union[Tuple[int, int, int, int], int],
        vision_width: int,
        vision_patch_size: int,
        # text
        context_length: int,
        vocab_size: int,
        transformer_width: int,
        transformer_heads: int,
        transformer_layers: int,
    ):
        super().__init__()

        self.context_length = context_length

        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNet(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width,
            )
        else:
            vision_heads = vision_width // 64
            self.visual = VisionTransformer(
                input_resolution=image_resolution,
                patch_size=vision_patch_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=embed_dim,
            )

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask(),
        )

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(
            torch.empty(self.context_length, transformer_width)
        )
        self.ln_final = LayerNorm(transformer_width)

        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        if isinstance(self.visual, ModifiedResNet):
            if self.visual.attnpool is not None:
                std = self.visual.attnpool.c_proj.in_features**-0.5
                nn.init.normal_(self.visual.attnpool.q_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.k_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.v_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.c_proj.weight, std=std)

            for resnet_block in [
                self.visual.layer1,
                self.visual.layer2,
                self.visual.layer3,
                self.visual.layer4,
            ]:
                for name, param in resnet_block.named_parameters():
                    if name.endswith("bn3.weight"):
                        nn.init.zeros_(param)

        proj_std = (self.transformer.width**-0.5) * (
            (2 * self.transformer.layers) ** -0.5
        )
        attn_std = self.transformer.width**-0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width**-0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    @property
    def dtype(self):
        visual = (
            self.visual.module
            if isinstance(self.visual, nn.DataParallel)
            else self.visual
        )
        return visual.conv1.weight.dtype

    def encode_image(self, image):
        return self.visual(image.type(self.dtype))

    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

        return x

    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        # normalized features
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_image, logits_per_text


# =========================
# ======== LoRA CLIP ======
# =========================


class LoRACLIP(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        # vision
        image_resolution: int,
        vision_layers: Union[Tuple[int, int, int, int], int],
        vision_width: int,
        vision_patch_size: int,
        # text
        context_length: int,
        vocab_size: int,
        transformer_width: int,
        transformer_heads: int,
        transformer_layers: int,
        r: int,
        lora_mode: str,
        bridge_r: int = 0,
        bridge_lora_mode: str = "",
        bridge_full_tune: bool = False,
    ):
        super().__init__()

        self.context_length = context_length

        # Parse lora_mode. Use token parsing so visual_mlp/text_mlp do not
        # accidentally trigger the legacy global "mlp" switch.
        mode_tokens = set(str(lora_mode).split("+"))
        enable_vision = "vision" in mode_tokens
        enable_text = "text" in mode_tokens
        only_kv_flag = "only_kv" in mode_tokens
        mlp_lora_flag = "mlp" in mode_tokens
        visual_mlp_flag = mlp_lora_flag or ("visual_mlp" in mode_tokens)
        text_mlp_flag = mlp_lora_flag or ("text_mlp" in mode_tokens)
        visual_qkv_flag = ("visual_q" in mode_tokens) or ("visual_qkv" in mode_tokens)
        visual_attn_enabled = "no_visual_attn" not in mode_tokens
        use_gelu_flag = ("gelu" in mode_tokens) and ("quickgelu" not in mode_tokens)
        add_adapter = "adapter" in mode_tokens
        bridge_visual = ("visual" in bridge_lora_mode) and (
            bridge_r > 0 or bridge_full_tune
        )
        bridge_text = ("text" in bridge_lora_mode) and (
            bridge_r > 0 or bridge_full_tune
        )

        # -------- Vision backbone --------
        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNet(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width,
            )
        else:
            vision_heads = vision_width // 64
            if enable_vision:
                self.visual = LoRAVisionTransformer(
                    input_resolution=image_resolution,
                    patch_size=vision_patch_size,
                    width=vision_width,
                    layers=vision_layers,
                    heads=vision_heads,
                    output_dim=embed_dim,
                    r=r,
                    bridge_r=bridge_r if bridge_visual else 0,
                    bridge_full_tune=bridge_full_tune and bridge_visual,
                    only_kv=only_kv_flag,
                    mlp_lora=visual_mlp_flag,
                    qkv_lora=visual_qkv_flag,
                    attn_lora_enabled=visual_attn_enabled,
                    add_adapter=add_adapter,
                    use_gelu=use_gelu_flag,
                )
            else:
                self.visual = VisionTransformer(
                    input_resolution=image_resolution,
                    patch_size=vision_patch_size,
                    width=vision_width,
                    layers=vision_layers,
                    heads=vision_heads,
                    output_dim=embed_dim,
                    use_gelu=use_gelu_flag,
                )

        # -------- Text transformer --------
        if enable_text:
            self.transformer = LoRATransformer(
                width=transformer_width,
                layers=transformer_layers,
                heads=transformer_heads,
                attn_mask=self.build_attention_mask(),
                r=r,
                only_kv=only_kv_flag,
                mlp_lora=text_mlp_flag,
                qkv_lora=False,
                attn_lora_enabled=True,
                add_adapter=add_adapter,
                use_gelu=use_gelu_flag,
            )
        else:
            self.transformer = Transformer(
                width=transformer_width,
                layers=transformer_layers,
                heads=transformer_heads,
                attn_mask=self.build_attention_mask(),
                use_gelu=use_gelu_flag,
            )

        self.vocab_size = vocab_size

        self.positional_embedding = nn.Parameter(
            torch.empty(self.context_length, transformer_width)
        )
        self.ln_final = LayerNorm(transformer_width)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))

        # Token embedding / text projection LoRA follows the original loader rule:
        # with K/V-only attention they remain ordinary frozen modules.
        if bridge_full_tune and bridge_text:
            self.lora_text_projection = nn.Linear(
                transformer_width, embed_dim, bias=False
            )
            self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        elif bridge_text:
            self.lora_text_projection = lora.Linear(
                transformer_width,
                embed_dim,
                r=bridge_r,
                bias=False,
                merge_weights=False,
            )
            self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        elif enable_text and (not only_kv_flag):
            self.lora_text_projection = lora.Linear(
                transformer_width, embed_dim, r=r, bias=False
            )
            self.token_embedding = lora.Embedding(vocab_size, transformer_width, r=r)
        else:
            self.lora_text_projection = nn.Linear(
                transformer_width, embed_dim, bias=False
            )
            self.token_embedding = nn.Embedding(vocab_size, transformer_width)

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        # Text projection
        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width**-0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    @property
    def dtype(self):
        visual = self.visual.module if hasattr(self.visual, "module") else self.visual
        return visual.conv1.weight.dtype

    def encode_image(self, image):
        return self.visual(image.type(self.dtype))

    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # Select the EOT token.
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
        x = self.lora_text_projection(x)
        return x

    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        # normalized features
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_image, logits_per_text


# =========================
# ===== dtype converters ===
# =========================


def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [
                *[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]],
                "in_proj_bias",
                "bias_k",
                "bias_v",
            ]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    if hasattr(attr, "weight"):
                        attr.weight.data = attr.weight.data.half()
                        if getattr(attr, "bias", None) is not None:
                            attr.bias.data = attr.bias.data.half()
                    else:
                        attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def convert_weights_lora_model(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, lora.MultiheadAttention):
            for attr in [
                *[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]],
                "in_proj_bias",
                "bias_k",
                "bias_v",
                *[f"{s}_proj_weight_lora_A" for s in ["in", "q", "k", "v"]],
                *[f"{s}_proj_weight_lora_B" for s in ["in", "q", "k", "v"]],
            ]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    if hasattr(attr, "weight"):
                        attr.weight.data = attr.weight.data.half()
                        if getattr(attr, "bias", None) is not None:
                            attr.bias.data = attr.bias.data.half()
                    else:
                        attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


# =========================
# ======= builders =========
# =========================


def build_model(state_dict: dict):
    vit = ("visual.proj" in state_dict) or ("visual.proj.weight" in state_dict)

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len(
            [
                k
                for k in state_dict.keys()
                if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")
            ]
        )
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round(
            (state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5
        )
        image_resolution = vision_patch_size * grid_size
    else:
        counts: list = [
            len(
                set(
                    k.split(".")[2]
                    for k in state_dict
                    if k.startswith(f"visual.layer{b}")
                )
            )
            for b in [1, 2, 3, 4]
        ]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round(
            (state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5
        )
        vision_patch_size = None
        assert (
            output_width**2 + 1
            == state_dict["visual.attnpool.positional_embedding"].shape[0]
        )
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(
        set(
            k.split(".")[2] for k in state_dict if k.startswith("transformer.resblocks")
        )
    )

    model = CLIP(
        embed_dim,
        image_resolution,
        vision_layers,
        vision_width,
        vision_patch_size,
        context_length,
        vocab_size,
        transformer_width,
        transformer_heads,
        transformer_layers,
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    convert_weights(model)
    model.load_state_dict(state_dict)
    return model.eval()


def build_LoRA_model(
    state_dict: dict,
    r: int,
    lora_mode: str,
    bridge_r: int = 0,
    bridge_lora_mode: str = "",
    bridge_full_tune: bool = False,
):
    vit = ("visual.proj" in state_dict) or ("visual.proj.weight" in state_dict)

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len(
            [
                k
                for k in state_dict.keys()
                if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")
            ]
        )
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round(
            (state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5
        )
        image_resolution = vision_patch_size * grid_size
    else:
        counts: list = [
            len(
                set(
                    k.split(".")[2]
                    for k in state_dict
                    if k.startswith(f"visual.layer{b}")
                )
            )
            for b in [1, 2, 3, 4]
        ]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round(
            (state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5
        )
        vision_patch_size = None
        assert (
            output_width**2 + 1
            == state_dict["visual.attnpool.positional_embedding"].shape[0]
        )
        image_resolution = output_width * 32

    # For K/V-only LoRA, split in_proj_weight into separate q/k/v weights.
    if "only_kv" in lora_mode:
        for name, param in list(state_dict.items()):
            if "transformer.resblocks." in name and "in_proj_weight" in name:
                shape_chunk = param.shape[0] // 3
                state_dict[name.replace("in_proj_weight", "q_proj_weight")] = param[
                    : 1 * shape_chunk
                ].clone()
                state_dict[name.replace("in_proj_weight", "k_proj_weight")] = param[
                    1 * shape_chunk : 2 * shape_chunk
                ].clone()
                state_dict[name.replace("in_proj_weight", "v_proj_weight")] = param[
                    2 * shape_chunk : 3 * shape_chunk
                ].clone()
                del state_dict[name]

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(
        set(
            k.split(".")[2] for k in state_dict if k.startswith("transformer.resblocks")
        )
    )

    model = LoRACLIP(
        embed_dim,
        image_resolution,
        vision_layers,
        vision_width,
        vision_patch_size,
        context_length,
        vocab_size,
        transformer_width,
        transformer_heads,
        transformer_layers,
        r,
        lora_mode,
        bridge_r=bridge_r,
        bridge_lora_mode=bridge_lora_mode,
        bridge_full_tune=bridge_full_tune,
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    new_state_dict = state_dict
    if (
        not bridge_full_tune
        and hasattr(model.visual, "proj")
        and isinstance(model.visual.proj, nn.Module)
        and "visual.proj" in state_dict
    ):
        new_state_dict["visual.proj.weight"] = state_dict["visual.proj"].T
        del new_state_dict["visual.proj"]
    new_state_dict["lora_text_projection.weight"] = state_dict["text_projection"].T

    res = model.load_state_dict(new_state_dict, strict=False)
    missing_keys = [
        x for x in res.missing_keys if "lora_" not in x
    ]  # ignore LoRA extra weights
    unexpected_keys = res.unexpected_keys

    print("Model loaded")
    if len(missing_keys) != 0:
        print(f"Missing keys: {missing_keys}")
    if len(unexpected_keys) != 0:
        print(f"Unexpected keys: {unexpected_keys}")
    print(" ")

    # Use the local trainability policy instead of the generic LoRA helper.
    configure_trainable_lora(
        model,
        lora_mode,
        freeze_all=True,
        bridge_full_tune=bridge_full_tune,
        bridge_lora_mode=bridge_lora_mode,
    )

    # Enable this conversion only when half precision is desired.
    # convert_weights_lora_model(model)

    return model.eval()


# =========================
# === LoRA inspection and trainability ===
# =========================


def _is_lora_param_name(name: str) -> bool:
    return "lora" in name.lower()


def _role_of_lora_param(name: str) -> str:
    """
    Classify LoRA parameters into attention, MLP, and other roles.
    Supports both weight_lora_A/B and lora_A/B naming styles.
    """
    n = name.lower().replace(":", ".")
    role = "other"

    # Attention side.
    if (
        ("attn" in n)
        or (".attention" in n)
        or ("in_proj_" in n)
        or ("q_proj" in n)
        or ("k_proj" in n)
        or ("v_proj" in n)
    ):
        if any(tok in n for tok in ["k_proj", ".k.", ".k_", "in_proj_k", ".key"]):
            role = "attn.k"
        elif any(tok in n for tok in ["v_proj", ".v.", ".v_", "in_proj_v", ".value"]):
            role = "attn.v"
        elif any(tok in n for tok in ["q_proj", ".q.", ".q_", "in_proj_q", ".query"]):
            role = "attn.q"

    # MLP side.
    if ".mlp." in n:
        if ("c_fc" in n) or ("c.fc" in n):
            role = "mlp.c_fc"
        if ("c_proj" in n) or ("c.proj" in n):
            role = "mlp.c_proj"

    return role


def print_lora_param_inventory(
    model: nn.Module, max_examples_per_bucket: int = 8
) -> None:
    """
    Print LoRA-like parameters grouped by role.
    """
    buckets: Dict[str, List[_Tuple[str, nn.Parameter]]] = {}
    for name, p in model.named_parameters():
        if _is_lora_param_name(name):
            role = _role_of_lora_param(name)
            buckets.setdefault(role, []).append((name, p))

    total = sum(len(v) for v in buckets.values())
    print("\n=== LoRA parameter inventory ===")
    print(f"Total LoRA-like params: {total}")
    for role in sorted(buckets.keys()):
        params = buckets[role]
        print(f"[{role:10s}] count={len(params)}")
        for i, (n, p) in enumerate(params[:max_examples_per_bucket]):
            print(f"  - {n} | shape={tuple(p.shape)} | requires_grad={p.requires_grad}")
    unknown = [n for n, _ in buckets.get("other", [])]
    if unknown:
        print(f"[WARN] Unclassified LoRA params: {len(unknown)} (sample below)")
        for n in unknown[:max_examples_per_bucket]:
            print("  -", n)
    print("================================\n")


def configure_trainable_lora(
    model: nn.Module,
    lora_mode: str,
    freeze_all: bool = True,
    bridge_full_tune: bool = False,
    bridge_lora_mode: str = "",
) -> None:
    """
    Set requires_grad according to lora_mode:
      - 'vision' enables visual LoRA training; 'text' enables text LoRA training.
      - K/V attention LoRA is trained by default; Q is trained only when requested.
      - 'mlp' enables LoRA for MLP c_fc and c_proj modules.
    """
    mode_tokens = set(str(lora_mode).split("+"))
    enable_vision = "vision" in mode_tokens
    enable_text = "text" in mode_tokens
    use_q = ("visual_q" in mode_tokens) or ("visual_qkv" in mode_tokens)
    use_mlp = (
        ("mlp" in mode_tokens)
        or ("visual_mlp" in mode_tokens)
        or ("text_mlp" in mode_tokens)
    )
    bridge_tokens = set(str(bridge_lora_mode).split("+"))
    bridge_visual = "visual" in bridge_tokens
    bridge_text = "text" in bridge_tokens

    # Freeze all parameters first unless the caller already did so.
    if freeze_all:
        for _, p in model.named_parameters():
            p.requires_grad = False

    def want(role: str) -> bool:
        # Q is disabled unless explicitly requested.
        if role.startswith("attn."):
            return (role in ("attn.k", "attn.v")) or (use_q and role == "attn.q")
        if role.startswith("mlp."):
            return use_mlp
        return False

    # Visual side.
    if enable_vision:
        for name, p in model.named_parameters():
            if not _is_lora_param_name(name):
                continue
            if not name.startswith("visual."):
                continue
            role = _role_of_lora_param(name)
            if want(role):
                p.requires_grad = True

    # Text side.
    if enable_text:
        for name, p in model.named_parameters():
            if not _is_lora_param_name(name):
                continue
            if not name.startswith("transformer."):
                continue
            role = _role_of_lora_param(name)
            if want(role):
                p.requires_grad = True

    # Bridge full-tuning enables the corresponding original bridge parameters.
    if bridge_full_tune:
        for name, p in model.named_parameters():
            nl = name.lower()
            if bridge_visual and nl.endswith("visual.proj"):
                p.requires_grad = True
            if bridge_text and nl.endswith("lora_text_projection.weight"):
                p.requires_grad = True

    # Keep token embedding and the text projection frozen unless bridge full-tuning asks otherwise.
    for name, p in model.named_parameters():
        if "token_embedding" in name:
            p.requires_grad = False
        if ("lora_text_projection" in name) and not (
            bridge_full_tune and bridge_text and name.lower().endswith("weight")
        ):
            p.requires_grad = False

    # Print the final trainability inventory.
    print_lora_param_inventory(model)


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 4:
        ckpt = sys.argv[1]
        r = int(sys.argv[2])
        mode = sys.argv[3]
        sd = torch.load(ckpt, map_location="cpu")
        mdl = build_LoRA_model(sd, r=r, lora_mode=mode)
        print("Done.")
    else:
        print(
            "Usage: python model.py <state_dict_path> <r> <lora_mode>\n"
            "Example: python model.py ./ViT-B-16.pt 8 vision+only_kv+mlp"
        )
