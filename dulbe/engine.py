"""DuLBE class-incremental CLIP runner.

The adapted visual LoRA basis is split into the shared S branch and the
residual R branch used in the paper. Internal variable names that still use
``g`` and ``i`` are legacy aliases for S and R, respectively.

For each task, DuLBE estimates current-task activation and prospective-gradient
statistics before training. These statistics initialize the S/R bases without
updating the model. Class visual prototypes and text prototypes are then linked
by geodesic bridge prototypes for reliability-guided prediction.
"""

from __future__ import annotations
import copy
import json
import math
import os
import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, Sequence
import clip
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as tv_transforms

ROOT = Path(__file__).resolve().parents[1]
from continual_clip import utils
from continual_clip.datasets import build_cl_scenarios
from continual_clip.models import load_model
from loraclip.loralib.layers import Linear, MultiheadAttention

ENGINE_CARS_PROMPT_TEMPLATES = (
    "a photo of a {}.",
    "a photo of the {}.",
    "a photo of my {}.",
    "i love my {}!",
    "a photo of my dirty {}.",
    "a photo of my clean {}.",
    "a photo of my new {}.",
    "a photo of my old {}.",
)
ENGINE_CIFAR_PROMPT_TEMPLATES = (
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a black and white photo of a {}.",
    "a low contrast photo of a {}.",
    "a high contrast photo of a {}.",
    "a bad photo of a {}.",
    "a good photo of a {}.",
    "a photo of a small {}.",
    "a photo of a big {}.",
    "a photo of the {}.",
    "a blurry photo of the {}.",
    "a black and white photo of the {}.",
    "a low contrast photo of the {}.",
    "a high contrast photo of the {}.",
    "a bad photo of the {}.",
    "a good photo of the {}.",
    "a photo of the small {}.",
    "a photo of the big {}.",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


class RandomPatchMask:
    """Mask random ViT-aligned image patches after ToTensor and before Normalize."""

    def __init__(
        self,
        patch_size: int = 16,
        mask_ratio: float = 0.3,
        p: float = 0.5,
        mode: str = "zero",
    ) -> None:
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)
        self.p = float(p)
        self.mode = str(mode)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.mask_ratio <= 0.0 or random.random() > self.p:
            return img
        if not torch.is_tensor(img) or img.ndim != 3:
            return img
        c, h, w = img.shape
        patch = max(1, self.patch_size)
        n_h = h // patch
        n_w = w // patch
        if n_h == 0 or n_w == 0:
            return img
        num_patches = n_h * n_w
        num_mask = max(1, int(self.mask_ratio * num_patches))
        patch_idx = torch.randperm(num_patches)[:num_mask]
        fill = (
            img.mean(dim=(1, 2), keepdim=True).expand_as(img)
            if self.mode == "mean"
            else torch.zeros_like(img)
        )
        img = img.clone()
        for idx in patch_idx:
            i = int(idx // n_w)
            j = int(idx % n_w)
            h0 = i * patch
            w0 = j * patch
            img[:, h0 : h0 + patch, w0 : w0 + patch] = fill[
                :, h0 : h0 + patch, w0 : w0 + patch
            ]
        return img


def _maybe_wrap_visual_dataparallel(model, enabled: bool) -> bool:
    """Split only visual forwards across visible GPUs to reduce activation memory."""
    return False
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print(
            "[WARN] --visual-dataparallel requested but fewer than 2 CUDA devices are visible; falling back to single-GPU visual tower."
        )
        return False
    if isinstance(model.model.visual, torch.nn.DataParallel):
        return True
    device_ids = list(range(torch.cuda.device_count()))
    model.model.visual = torch.nn.DataParallel(
        model.model.visual, device_ids=device_ids
    )
    print(
        "[MultiGPU] visual tower DataParallel enabled on visible devices={0}".format(
            device_ids
        )
    )
    return True


def _current_task_bounds(cfg, task_id: int) -> tuple[int, int]:
    start = (
        0
        if task_id == 0
        else int(cfg.initial_increment) + (task_id - 1) * int(cfg.increment)
    )
    end = int(cfg.initial_increment) if task_id == 0 else start + int(cfg.increment)
    if hasattr(cfg, "class_order"):
        end = min(end, len(cfg.class_order))
    return (start, end)


def _seen_class_count(cfg, task_id: int) -> int:
    count = int(cfg.initial_increment + task_id * cfg.increment)
    if hasattr(cfg, "class_order"):
        count = min(count, len(cfg.class_order))
    return count


def _clean_class_name(name) -> str:
    return str(name).replace("_", " ")


def _all_class_tokens(
    model, class_names: Sequence[str], device: torch.device
) -> torch.Tensor:
    prompts = [model.prompt_template.format(_clean_class_name(n)) for n in class_names]
    return clip.tokenize(prompts).to(device)


def _parse_eval_prompt_templates(raw: str, default_template: str) -> list[str]:
    raw = str(raw or "").strip()
    if not raw:
        return [str(default_template)]
    if raw.lower() in {"engine_cars", "engine-cars", "cars_engine", "cars-engine"}:
        return list(ENGINE_CARS_PROMPT_TEMPLATES)
    if raw.lower() in {"engine_cifar", "engine-cifar", "cifar_engine", "cifar-engine"}:
        return list(ENGINE_CIFAR_PROMPT_TEMPLATES)
    if "||" in raw:
        templates = [x.strip() for x in raw.split("||") if x.strip()]
    else:
        templates = [x.strip() for x in raw.split(";") if x.strip()]
    return templates or [str(default_template)]


def _all_class_tokens_from_templates(
    class_names: Sequence[str], templates: Sequence[str], device: torch.device
) -> torch.Tensor:
    token_sets = []
    for tmpl in templates:
        prompts = [str(tmpl).format(_clean_class_name(n)) for n in class_names]
        token_sets.append(clip.tokenize(prompts))
    if len(token_sets) == 1:
        return token_sets[0].to(device)
    return torch.stack(token_sets, dim=0).to(device)


def _select_class_tokens(tokens_all: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    if tokens_all.ndim == 3:
        return tokens_all.index_select(1, idx)
    return tokens_all.index_select(0, idx)


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def _build_engine_square_transform(size: int = 224):
    return tv_transforms.Compose(
        [
            tv_transforms.Resize(
                (int(224), int(224)),
                interpolation=tv_transforms.InterpolationMode.BICUBIC,
            ),
            tv_transforms.CenterCrop((int(224), int(224))),
            _convert_image_to_rgb,
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


def _build_train_transform(base_transform, args):
    """Optionally add train-only image augmentation while keeping eval deterministic."""
    use_random_aug = bool(args.train_random_aug)
    use_patch_mask = bool(args.train_patch_mask)
    if not use_random_aug and (not use_patch_mask):
        return base_transform
    if not hasattr(base_transform, "transforms"):
        raise RuntimeError(
            "Train augmentation expects a torchvision Compose-like transform."
        )
    base_steps = list(base_transform.transforms)
    if use_random_aug and len(base_steps) < 4:
        raise RuntimeError(
            "--train-random-aug could not parse the base CLIP transform."
        )
    if use_random_aug:
        size = int(args.train_random_crop_size)
        interpolation = getattr(base_steps[0], "interpolation", None)
        crop_kwargs = {
            "size": size,
            "scale": (float(args.train_random_crop_scale_min), 1.0),
        }
        if interpolation is not None:
            crop_kwargs["interpolation"] = interpolation
        train_steps = [
            tv_transforms.RandomResizedCrop(**crop_kwargs),
            tv_transforms.RandomHorizontalFlip(p=float(args.train_random_hflip_p)),
            *base_steps[2:],
        ]
    else:
        train_steps = list(base_steps)
    if use_patch_mask:
        patch_mask = RandomPatchMask(
            patch_size=int(args.train_patch_mask_size),
            mask_ratio=float(args.train_patch_mask_ratio),
            p=float(args.train_patch_mask_p),
            mode=str(args.train_patch_mask_mode),
        )
        normalize_idx = None
        for i, step in enumerate(train_steps):
            if "normalize" in step.__class__.__name__.lower():
                normalize_idx = i
                break
        if normalize_idx is None:
            train_steps.append(patch_mask)
        else:
            train_steps = (
                train_steps[:normalize_idx] + [patch_mask] + train_steps[normalize_idx:]
            )
    return tv_transforms.Compose(train_steps)


@torch.no_grad()
def _encode_text_tokens(
    model,
    tokens: torch.Tensor,
    prompt_context: torch.Tensor | None = None,
    prompt_base: torch.Tensor | None = None,
    prompt_init_feat: torch.Tensor | None = None,
    prompt_residual_scale: float = 1.0,
) -> torch.Tensor:
    feats = model.model.encode_text(tokens)
    if isinstance(feats, (list, tuple)):
        feats = feats[0]
    if feats.ndim == 3:
        feats = feats.mean(dim=0)
    return F.normalize(feats.float(), dim=-1)


@torch.no_grad()
def _encode_text_tokens_eval(
    model,
    tokens: torch.Tensor,
    prompt_context: torch.Tensor | None = None,
    prompt_base: torch.Tensor | None = None,
    prompt_init_feat: torch.Tensor | None = None,
    prompt_residual_scale: float = 1.0,
) -> torch.Tensor:
    if tokens.ndim == 3:
        num_templates, num_classes, context_len = tokens.shape
        flat_tokens = tokens.reshape(num_templates * num_classes, context_len)
        feats = _encode_text_tokens(model, flat_tokens)
        feats = feats.reshape(num_templates, num_classes, -1)
        feats = F.normalize(feats.float(), dim=-1).mean(dim=0)
        return F.normalize(feats.float(), dim=-1)
    return _encode_text_tokens(model, tokens, None, None, None, 1.0)


def _encode_text_tokens_train(
    model,
    tokens: torch.Tensor,
    prompt_context: torch.Tensor | None = None,
    prompt_base: torch.Tensor | None = None,
    prompt_init_feat: torch.Tensor | None = None,
    prompt_residual_scale: float = 1.0,
) -> torch.Tensor:
    feats = model.model.encode_text(tokens)
    if isinstance(feats, (list, tuple)):
        feats = feats[0]
    if feats.ndim == 3:
        feats = feats.mean(dim=0)
    return F.normalize(feats.float(), dim=-1)


def _iter_loda_attn_modules(model) -> Iterable[tuple[str, MultiheadAttention]]:
    for name, module in model.model.visual.named_modules():
        if (
            isinstance(module, MultiheadAttention)
            and getattr(module, "only_kv", False)
            and bool(getattr(module, "loda_enabled", True))
        ):
            if (
                module.k_proj_weight_lora_A is not None
                and module.v_proj_weight_lora_A is not None
            ):
                yield ("visual." + name, module)


def _iter_loda_attn_projection_loras(module: MultiheadAttention):
    for prefix in ("q", "k", "v"):
        weight = getattr(module, "{0}_proj_weight".format(prefix), None)
        lora_a = getattr(module, "{0}_proj_weight_lora_A".format(prefix), None)
        lora_b = getattr(module, "{0}_proj_weight_lora_B".format(prefix), None)
        if weight is not None and lora_a is not None and (lora_b is not None):
            yield (prefix, weight, lora_a, lora_b)


def _iter_loda_mlp_modules(model) -> Iterable[tuple[str, Linear]]:
    for name, module in model.model.visual.named_modules():
        if (
            isinstance(module, Linear)
            and ".mlp." in name
            and (int(getattr(module, "r", 0) or 0) > 0)
        ):
            if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                yield ("visual." + name, module)


def _iter_loda_bridge_proj_modules(model) -> Iterable[tuple[str, Linear]]:
    visual = model.model.visual
    if isinstance(visual, torch.nn.DataParallel):
        visual = visual.module
    proj = getattr(visual, "proj", None)
    if isinstance(proj, Linear) and int(getattr(proj, "r", 0) or 0) > 0:
        if hasattr(proj, "lora_A") and hasattr(proj, "lora_B"):
            yield ("visual.proj", proj)


def _iter_text_lora_modules(model) -> Iterable[tuple[str, torch.nn.Module]]:
    for name, module in model.model.named_modules():
        if name.startswith("visual."):
            continue
        if isinstance(module, MultiheadAttention):
            has_lora = any(
                (
                    getattr(module, attr, None) is not None
                    for attr in (
                        "in_proj_weight_lora_A",
                        "q_proj_weight_lora_A",
                        "k_proj_weight_lora_A",
                        "v_proj_weight_lora_A",
                    )
                )
            )
            if has_lora:
                yield (name, module)
        elif isinstance(module, Linear) and int(getattr(module, "r", 0) or 0) > 0:
            if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                yield (name, module)


def _set_loda_branch(model, branch: str) -> None:
    for name, module in _iter_loda_attn_modules(model):
        module.loda_branch = branch
    for _, module in _iter_loda_mlp_modules(model):
        module.loda_branch = branch
    for _, module in _iter_loda_bridge_proj_modules(model):
        module.loda_branch = branch


def _visual_block_index(name: str) -> int | None:
    match = re.search("resblocks\\.(\\d+)", name)
    return int(match.group(1)) if match else None


@torch.no_grad()
def _clear_loda_g_ib(model) -> None:
    for _, module in list(_iter_loda_attn_modules(model)) + list(
        _iter_loda_mlp_modules(model)
    ):
        module.loda_ib_active = False
        module.loda_ib_mix = 0.0
        module.loda_ib_std = None
        module.loda_ib_scope = "all"


def _set_text_lora_active_rank(model, rank: int) -> None:
    rank = int(rank)
    for _, module in _iter_text_lora_modules(model):
        module.loda_g_rank = rank
        module.loda_i_rank = 0
        module.loda_branch = "g_only" if rank > 0 else "none"


def _disable_auto_merge(model) -> None:
    for module in model.modules():
        if hasattr(module, "merge_weights"):
            module.merge_weights = False


def _is_lora_a_name(name: str) -> bool:
    name = name.lower()
    return name.endswith("lora_a") or name.endswith("_lora_a")


def _is_lora_b_name(name: str) -> bool:
    name = name.lower()
    return name.endswith("lora_b") or name.endswith("_lora_b")


def _is_visual_param_name(name: str) -> bool:
    name = name.lower()
    return "visual." in name or "vision." in name


def _configure_loda_trainable(
    model,
    g_rank: int,
    i_rank: int,
    train_text_lora: bool = True,
    text_rank: int = 32,
    preserve_loda_ranks: bool = False,
    train_bridge_proj_gi: bool = False,
    bridge_proj_g_rank: int | None = None,
    bridge_proj_i_rank: int | None = None,
) -> list[torch.nn.Parameter]:
    trainable = []
    for _, param in model.named_parameters():
        param.requires_grad_(False)
    for _, module in _iter_loda_attn_modules(model):
        module.loda_g_rank = int(g_rank)
        module.loda_i_rank = int(i_rank)
        module.loda_branch = "full"
        for _, _, lora_a, lora_b in _iter_loda_attn_projection_loras(module):
            lora_a.requires_grad_(False)
            lora_b.requires_grad_(True)
            trainable.append(lora_b)
    for _, module in _iter_loda_mlp_modules(model):
        module.loda_g_rank = int(g_rank)
        module.loda_i_rank = int(i_rank)
        module.loda_branch = "full"
        module.lora_A.requires_grad_(False)
        module.lora_B.requires_grad_(True)
        trainable.append(module.lora_B)
    if train_bridge_proj_gi:
        local_g_rank = int(g_rank)
        local_i_rank = int(i_rank)
        for _, module in _iter_loda_bridge_proj_modules(model):
            module.loda_g_rank = int(local_g_rank)
            module.loda_i_rank = int(local_i_rank)
            module.loda_branch = "full"
            module.lora_A.requires_grad_(False)
            module.lora_B.requires_grad_(True)
            trainable.append(module.lora_B)
    _set_text_lora_active_rank(model, int(text_rank))
    for name, param in model.named_parameters():
        if _is_visual_param_name(name):
            continue
        if _is_lora_a_name(name):
            param.requires_grad_(False)
        elif _is_lora_b_name(name):
            param.requires_grad_(True)
            trainable.append(param)
    return trainable


def _configure_ordinary_visual_trainable(
    model, ordinary_rank: int, train_text_lora: bool = True, text_rank: int = 32
) -> list[torch.nn.Parameter]:
    trainable = []
    for _, param in model.named_parameters():
        param.requires_grad_(False)
    for _, module in _iter_loda_attn_modules(model):
        module.loda_g_rank = int(ordinary_rank)
        module.loda_i_rank = 0
        module.loda_branch = "g_only"
        for _, _, lora_a, lora_b in _iter_loda_attn_projection_loras(module):
            lora_a.requires_grad_(False)
            lora_b.requires_grad_(True)
            trainable.append(lora_b)
    for _, module in _iter_loda_mlp_modules(model):
        module.loda_g_rank = int(ordinary_rank)
        module.loda_i_rank = 0
        module.loda_branch = "g_only"
        module.lora_A.requires_grad_(False)
        module.lora_B.requires_grad_(True)
        trainable.append(module.lora_B)
    _set_text_lora_active_rank(model, int(text_rank))
    for name, param in model.named_parameters():
        if _is_visual_param_name(name):
            continue
        if _is_lora_a_name(name):
            param.requires_grad_(False)
        elif _is_lora_b_name(name):
            param.requires_grad_(True)
            trainable.append(param)
    return trainable


def _is_bridge_proj_param_name(name: str) -> bool:
    name = name.lower()
    return "visual.proj.lora_" in name or "visual.module.proj.lora_" in name


def _split_trainable_visual_text_bridge_lora(
    model, trainable: Sequence[torch.nn.Parameter]
) -> tuple[
    list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]
]:
    name_by_param = {id(param): name for name, param in model.named_parameters()}
    visual_params: list[torch.nn.Parameter] = []
    text_params: list[torch.nn.Parameter] = []
    bridge_params: list[torch.nn.Parameter] = []
    for param in trainable:
        name = name_by_param.get(id(param), "")
        if name and _is_bridge_proj_param_name(name):
            bridge_params.append(param)
        elif name and (not _is_visual_param_name(name)) and _is_lora_b_name(name):
            text_params.append(param)
        else:
            visual_params.append(param)
    return (visual_params, text_params, bridge_params)


@torch.no_grad()
def _zero_loda_B(model) -> None:
    for _, module in _iter_loda_attn_modules(model):
        for _, _, _lora_a, lora_b in _iter_loda_attn_projection_loras(module):
            lora_b.zero_()
    for _, module in _iter_loda_mlp_modules(model):
        module.lora_B.zero_()
    for _, module in _iter_loda_bridge_proj_modules(model):
        module.lora_B.zero_()


@torch.no_grad()
def _collect_visual_stats(
    model, loader: DataLoader, device: torch.device, max_batches: int
) -> Dict[str, torch.Tensor]:
    modules = (
        list(_iter_loda_attn_modules(model))
        + list(_iter_loda_mlp_modules(model))
        + list(_iter_loda_bridge_proj_modules(model))
    )
    stats: Dict[str, torch.Tensor] = {}
    handles = []
    lock = threading.Lock()

    def make_hook(name: str):

        def hook(module, inputs):
            x = inputs[0].detach().float()
            flat = x.reshape(-1, x.shape[-1])
            gram = flat.t().matmul(flat).to(device="cpu")
            with lock:
                if name not in stats:
                    stats[name] = gram
                else:
                    stats[name].add_(gram)

        return hook

    for name, module in modules:
        handles.append(module.register_forward_pre_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    _set_loda_branch(model, "full")
    for batch_idx, (inputs, *_rest) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        inputs = inputs.to(device)
        model.model.encode_image(inputs)
    for handle in handles:
        handle.remove()
    if was_training:
        model.train()
    return stats


def _collect_visual_ce_weight_grads(
    model,
    loader: DataLoader,
    tokens_cur: torch.Tensor,
    prompt_cur: torch.Tensor | None,
    prompt_cur_base: torch.Tensor | None,
    prompt_cur_init_feat: torch.Tensor | None,
    prompt_residual_scale: float,
    device: torch.device,
    block_start: int,
    max_batches: int,
) -> Dict[str, torch.Tensor]:
    """Accumulate global CE gradients w.r.t. target visual weights.

    The returned matrices have shape [out_dim, in_dim]. For attention modules,
    gradients from every enabled projection are row-concatenated so G^T G
    equals the summed plasticity score in the shared LoRA input subspace.
    """
    attn_modules = list(_iter_loda_attn_modules(model))
    mlp_modules = list(_iter_loda_mlp_modules(model))
    bridge_modules = list(_iter_loda_bridge_proj_modules(model))
    target_params = []
    for _, module in attn_modules:
        target_params.extend(
            [
                weight
                for _, weight, _lora_a, _lora_b in _iter_loda_attn_projection_loras(
                    module
                )
            ]
        )
    for _, module in mlp_modules:
        target_params.append(module.weight)
    for _, module in bridge_modules:
        target_params.append(module.weight)
    requires_grad_state = {
        param: bool(param.requires_grad) for param in model.parameters()
    }
    was_training = model.training
    for param in model.parameters():
        param.requires_grad_(False)
        param.grad = None
    for param in target_params:
        param.requires_grad_(True)
    grads: Dict[str, torch.Tensor] = {}
    model.eval()
    _set_loda_branch(model, "none")
    with torch.no_grad():
        text_cur = _encode_text_tokens(model, tokens_cur, None, None, None, 1.0)
        scale = model.model.logit_scale.exp().detach()
    total_seen = 0
    for batch_idx, (inputs, targets, *_rest) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        inputs = inputs.to(device)
        targets = targets.to(device).long()
        y = targets - int(block_start)
        model.zero_grad(set_to_none=True)
        image = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
        logits = scale * image.matmul(text_cur.t())
        loss = F.cross_entropy(logits, y, reduction="sum")
        loss.backward()
        total_seen += int(inputs.shape[0])
        for name, module in attn_modules:
            grad_parts = [
                weight.grad.detach().float()
                for _, weight, _lora_a, _lora_b in _iter_loda_attn_projection_loras(
                    module
                )
                if weight.grad is not None
            ]
            if not grad_parts:
                continue
            grad = torch.cat(grad_parts, dim=0)
            if name not in grads:
                grads[name] = grad.clone()
            else:
                grads[name].add_(grad)
        for name, module in mlp_modules:
            if module.weight.grad is None:
                continue
            grad = module.weight.grad.detach().float()
            if name not in grads:
                grads[name] = grad.clone()
            else:
                grads[name].add_(grad)
        for name, module in bridge_modules:
            if module.weight.grad is None:
                continue
            grad = module.weight.grad.detach().float()
            if name not in grads:
                grads[name] = grad.clone()
            else:
                grads[name].add_(grad)
    for param in model.parameters():
        param.grad = None
        param.requires_grad_(requires_grad_state.get(param, False))
    if was_training:
        model.train()
    else:
        model.eval()
    _set_loda_branch(model, "full")
    if total_seen > 0:
        inv = 1.0 / float(total_seen)
        grads = {name: grad.mul(inv) for name, grad in grads.items()}
    return grads


def _top_eigvecs(mat: torch.Tensor, rank: int) -> torch.Tensor:
    if rank <= 0:
        return mat.new_zeros((mat.shape[0], 0))
    mat = 0.5 * (mat + mat.t())
    eigvals, eigvecs = torch.linalg.eigh(mat)
    return eigvecs[:, -rank:].flip(dims=[1]).contiguous()


def _trace_normalized_sym(mat: torch.Tensor) -> torch.Tensor:
    mat = 0.5 * (mat + mat.t())
    return mat / torch.trace(mat).clamp_min(1e-12)


def _principal_cosines(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((0,))
    return torch.linalg.svdvals(a.t().matmul(b)).clamp(0.0, 1.0)


def _grad_support_projection_report(
    grad: torch.Tensor | None, basis: torch.Tensor, prefix: str
) -> dict:
    """Gradient energy captured by a right-side input subspace.

    grad has shape [out_dim, in_dim], while basis spans directions in the
    in_dim side. The ratio is ||grad basis||_F^2 / ||grad||_F^2.
    """
    if grad is None or basis.numel() == 0:
        return {}
    grad_f = grad.detach().to(device=basis.device, dtype=torch.float32)
    basis_f = basis.detach().to(device=grad_f.device, dtype=torch.float32)
    total = grad_f.pow(2).sum().clamp_min(1e-12)
    in_support = grad_f.matmul(basis_f).pow(2).sum()
    ratio = in_support.div(total).clamp(0.0, 1.0)
    return {
        "{0}_old_support_energy".format(prefix): float(ratio.detach().cpu().item()),
        "{0}_residual_energy".format(prefix): float(
            (1.0 - ratio).detach().cpu().item()
        ),
        "{0}_old_support_norm_sq".format(prefix): float(
            in_support.detach().cpu().item()
        ),
        "{0}_total_norm_sq".format(prefix): float(total.detach().cpu().item()),
    }


def _basis_coordinate_report(
    basis: torch.Tensor, subspace: torch.Tensor, prefix: str, top_k: int = 8
) -> dict:
    if basis.numel() == 0 or subspace.numel() == 0:
        return {
            "{0}_top4_mass".format("G_old_coord"): 0.0,
            "{0}_top_indices".format("G_old_coord"): [],
            "{0}_top_masses".format("G_old_coord"): [],
        }
    coord = basis.t().matmul(subspace)
    row_mass = coord.pow(2).sum(dim=1)
    k = min(int(8), int(row_mass.numel()))
    vals, inds = torch.topk(row_mass, k=k, largest=True, sorted=True)
    head = min(4, int(row_mass.numel()))
    return {
        "{0}_top4_mass".format("G_old_coord"): float(
            row_mass[:head].sum().detach().cpu().item()
        ),
        "{0}_top_indices".format("G_old_coord"): [
            int(x) for x in inds.detach().cpu().tolist()
        ],
        "{0}_top_masses".format("G_old_coord"): [
            float(x) for x in vals.detach().cpu().tolist()
        ],
    }


def _old_support_eigvecs(
    s_old: torch.Tensor,
    min_rank: int,
    old_support_rank: int,
    old_support_multiplier: int,
    old_support_energy: float,
) -> tuple[torch.Tensor, dict]:
    """Historical high-energy support, selected by energy ratio when requested."""
    dim = int(s_old.shape[0])
    min_rank = min(dim, max(1, int(min_rank)))
    old_sym = 0.5 * (s_old + s_old.t())
    trace = float(torch.trace(old_sym).detach().cpu().item())
    if trace <= 1e-12:
        return (old_sym.new_zeros((dim, 0)), {"support_rank": 0, "support_energy": 0.0})
    support_rank = (
        min(dim, max(min_rank, int(old_support_rank)))
        if int(old_support_rank) > 0
        else min(dim, max(min_rank, int(4) * min_rank))
    )
    u_old = _top_eigvecs(old_sym, support_rank)
    eigvals = torch.linalg.eigvalsh(old_sym).flip(dims=[0]).clamp_min(0)
    total = eigvals.sum().clamp_min(1e-12)
    energy = float(eigvals[:support_rank].sum().div(total).detach().cpu().item())
    return (u_old, {"support_rank": int(support_rank), "support_energy": energy})
    eta = min(max(float(0.0), 1e-06), 1.0)
    eigvals, eigvecs = torch.linalg.eigh(old_sym)
    eigvals = eigvals.flip(dims=[0])
    eigvecs = eigvecs.flip(dims=[1]).contiguous()
    pos_vals = eigvals.clamp_min(0)
    total = pos_vals.sum()
    if float(total.detach().cpu().item()) <= 1e-12:
        return (old_sym.new_zeros((dim, 0)), {"support_rank": 0, "support_energy": 0.0})
    cum = torch.cumsum(pos_vals, dim=0).div(total)
    hits = torch.nonzero(cum >= eta, as_tuple=False)
    support_rank = int(hits[0].item() + 1) if hits.numel() > 0 else dim
    support_rank = min(dim, max(min_rank, support_rank))
    support_energy = float(cum[support_rank - 1].detach().cpu().item())
    return (
        eigvecs[:, :support_rank].contiguous(),
        {"support_rank": int(support_rank), "support_energy": support_energy},
    )


def _shared_g_eigvecs(
    s_new: torch.Tensor,
    s_old: torch.Tensor,
    rank: int,
    mode: str,
    old_support_rank: int,
    old_support_multiplier: int,
    old_support_energy: float,
    rank_mode: str = "fixed",
    min_rank: int = 1,
    grad: torch.Tensor | None = None,
    grad_refine_candidate_multiplier: int = 8,
    grad_refine_score: str = "sandwich",
    grad_refine_weight: float = 0.7,
    grad_refine_energy_weight: float = 0.3,
) -> tuple[torch.Tensor, dict]:
    """Build the shared S basis.

    Report keys keep the legacy ``G`` prefix for checkpoint compatibility.

    joint: top directions of S_old + S_new.
    old_projected_new: top current-task directions inside a historical support.
    old_projected_new_grad: first mine a shared candidate in the historical
    support, then select CE-useful transferable directions inside it.
    old_grad: directly select the historical directions most activated by
    the current-task cross-modal CE gradient.
    """
    max_rank = int(rank)
    if max_rank <= 0:
        return (
            s_new.new_zeros((s_new.shape[0], 0)),
            {"G_support_rank": 0, "G_actual_rank": 0},
        )
    dim = int(s_new.shape[0])
    new_sym = 0.5 * (s_new + s_new.t())
    old_sym = 0.5 * (s_old + s_old.t())
    if (
        "old_grad" not in ("old_projected_new", "old_projected_new_grad", "old_grad")
        or float(torch.trace(old_sym).detach().cpu().item()) <= 1e-12
    ):
        u_g = _top_eigvecs(old_sym + new_sym, max_rank)
        return (
            u_g,
            {
                "G_support_rank": int(max_rank),
                "G_support_energy": 0.0,
                "G_old_projected": 0.0,
                "G_actual_rank": int(max_rank),
                "G_grad_refine": 0.0,
            },
        )
    u_old, support_report = _old_support_eigvecs(
        old_sym, max_rank, int(128), int(4), float(0.0)
    )
    support_rank = int(support_report["support_rank"])
    if support_rank <= 0:
        u_g = _top_eigvecs(new_sym, max_rank)
        return (
            u_g,
            {
                "G_support_rank": 0,
                "G_support_energy": 0.0,
                "G_old_projected": 0.0,
                "G_actual_rank": int(max_rank),
            },
        )
    projected_new = u_old.t().matmul(new_sym).matmul(u_old)
    actual_rank = min(max_rank, support_rank)
    adaptive_report = {}
    u_cand = u_old[:, :support_rank].contiguous()
    if grad is None:
        a = _top_eigvecs(projected_new, actual_rank)
        u_g = u_old.matmul(a)
        q, _ = torch.linalg.qr(u_g, mode="reduced")
        report = {
            "G_support_rank": int(support_rank),
            "G_support_energy": float(support_report["support_energy"]),
            "G_old_projected": 1.0,
            "G_old_grad": 1.0,
            "G_actual_rank": int(actual_rank),
            "G_grad_refine": 0.0,
            "G_grad_fallback": 1.0,
            "G_candidate_rank": int(support_rank),
        }
        report.update(adaptive_report)
        return (q[:, :actual_rank].contiguous(), report)
    grad = grad.to(device=s_new.device, dtype=torch.float32)
    cand_float = u_cand.to(dtype=torch.float32)
    grad_proj = grad.matmul(cand_float)
    grad_score = grad_proj.t().matmul(grad_proj)
    grad_score = _trace_normalized_sym(grad_score)
    energy_score = u_cand.t().matmul(new_sym).matmul(u_cand)
    energy_score = _trace_normalized_sym(energy_score)
    score = float(1.0) * grad_score.to(dtype=new_sym.dtype) + float(0.0) * energy_score
    score = _trace_normalized_sym(score)
    a = _top_eigvecs(score, actual_rank)
    u_g = u_cand.matmul(a)
    q, _ = torch.linalg.qr(u_g, mode="reduced")
    q = q[:, :actual_rank].contiguous()
    final_grad_proj = grad.matmul(q.to(dtype=torch.float32))
    energy_a = _top_eigvecs(energy_score, actual_rank)
    energy_top = u_cand.matmul(energy_a)
    energy_top, _ = torch.linalg.qr(energy_top, mode="reduced")
    energy_top = energy_top[:, :actual_rank].contiguous()
    energy_cos = _principal_cosines(q, energy_top)
    energy_overlap = (
        energy_cos.pow(2).mean() if energy_cos.numel() > 0 else q.new_tensor(0.0)
    )
    report = {
        "G_support_rank": int(support_rank),
        "G_support_energy": float(support_report["support_energy"]),
        "G_old_projected": 1.0,
        "G_old_grad": 1.0,
        "G_actual_rank": int(actual_rank),
        "G_grad_refine": 1.0,
        "G_candidate_rank": int(support_rank),
        "G_grad_score": float(final_grad_proj.pow(2).sum().detach().cpu().item()),
        "G_candidate_energy": float(
            torch.trace(u_cand.t().matmul(new_sym).matmul(u_cand))
            .div(torch.trace(new_sym).clamp_min(1e-12))
            .detach()
            .cpu()
            .item()
        ),
        "G_energy_top4_overlap": float(energy_overlap.detach().cpu().item()),
        "G_energy_top4_cos_min": (
            float(energy_cos.min().detach().cpu().item())
            if energy_cos.numel() > 0
            else 0.0
        ),
        "G_energy_top4_cos_mean": (
            float(energy_cos.mean().detach().cpu().item())
            if energy_cos.numel() > 0
            else 0.0
        ),
    }
    report.update(_basis_coordinate_report(u_old, q, "G_old_coord"))
    report.update(adaptive_report)
    return (q, report)
    a = _top_eigvecs(projected_new, actual_rank)
    u_g = u_old.matmul(a)
    q, _ = torch.linalg.qr(u_g, mode="reduced")
    report = {
        "G_support_rank": int(support_rank),
        "G_support_energy": float(support_report["support_energy"]),
        "G_old_projected": 1.0,
        "G_actual_rank": int(actual_rank),
        "G_grad_refine": 0.0,
    }
    report.update(adaptive_report)
    return (q[:, :actual_rank].contiguous(), report)


def _old_residual_eigvecs(
    s_new: torch.Tensor,
    s_old: torch.Tensor,
    rank: int,
    g_rank: int,
    old_support_rank: int,
    old_support_multiplier: int,
    old_support_energy: float,
) -> tuple[torch.Tensor, dict]:
    """Pick residual R directions that lie outside the historical support."""
    if rank <= 0:
        return (
            s_new.new_zeros((s_new.shape[0], 0)),
            {"I_old_residual": 0.0, "I_old_support_rank": 0},
        )
    dim = int(s_new.shape[0])
    new_sym = 0.5 * (s_new + s_new.t())
    old_sym = 0.5 * (s_old + s_old.t())
    if float(torch.trace(old_sym).detach().cpu().item()) <= 1e-12:
        u_i = _top_eigvecs(new_sym, rank)
        return (
            u_i,
            {
                "I_old_residual": 0.0,
                "I_old_residual_fallback": 1.0,
                "I_old_support_rank": 0,
                "I_residual_pool": 1.0,
            },
        )
    u_old, support_report = _old_support_eigvecs(
        old_sym, max(rank, int(g_rank)), int(64), int(4), float(0.0)
    )
    support_rank = int(support_report["support_rank"])
    if support_rank <= 0:
        u_i = _top_eigvecs(new_sym, rank)
        return (
            u_i,
            {
                "I_old_residual": 0.0,
                "I_old_residual_fallback": 1.0,
                "I_old_support_rank": 0,
                "I_old_support_energy": 0.0,
                "I_residual_pool": 1.0,
            },
        )
    old_new = u_old.t().matmul(new_sym)
    residual = (
        new_sym
        - u_old.matmul(old_new)
        - old_new.t().matmul(u_old.t())
        + u_old.matmul(old_new.matmul(u_old)).matmul(u_old.t())
    )
    residual = 0.5 * (residual + residual.t())
    u_i = _top_eigvecs(residual, rank)
    u_i = u_i - u_old.matmul(u_old.t().matmul(u_i))
    q, _ = torch.linalg.qr(u_i, mode="reduced")
    u_i = q[:, :rank].contiguous()
    denom = torch.trace(new_sym).clamp_min(1e-12)
    residual_pool = float(torch.trace(residual).div(denom).detach().cpu().item())
    support_overlap = float(
        u_old.t().matmul(u_i).pow(2).sum().div(max(1, rank)).detach().cpu().item()
    )
    return (
        u_i,
        {
            "I_old_residual": 1.0,
            "I_old_support_rank": int(support_rank),
            "I_old_support_energy": float(support_report["support_energy"]),
            "I_residual_pool": residual_pool,
            "I_support_overlap": support_overlap,
        },
    )


def _old_complement_grad_eigvecs(
    s_new: torch.Tensor,
    s_old: torch.Tensor,
    grad: torch.Tensor | None,
    rank: int,
    g_rank: int,
    old_support_rank: int,
    old_support_multiplier: int,
    old_support_energy: float,
) -> tuple[torch.Tensor, dict]:
    """Pick CE-gradient-sensitive R directions outside the old support.

    Unlike old_residual_grad, this does not first mine current-task residual
    energy candidates. It directly selects top gradient-projection directions
    in the complement of the historical high-energy support.
    """
    if rank <= 0:
        return (s_new.new_zeros((s_new.shape[0], 0)), {"I_old_complement_grad": 0.0})
    if grad is None:
        u_i, report = _old_residual_eigvecs(
            s_new, s_old, rank, g_rank, int(64), int(4), float(0.0)
        )
        report.update({"I_grad_fallback": 1.0, "I_old_complement_grad": 1.0})
        return (u_i, report)
    dim = int(s_new.shape[0])
    old_sym = 0.5 * (s_old + s_old.t())
    new_sym = 0.5 * (s_new + s_new.t())
    grad = grad.to(device=s_new.device, dtype=torch.float32)
    if float(torch.trace(old_sym).detach().cpu().item()) <= 1e-12:
        grad_score = grad.t().matmul(grad).to(dtype=s_new.dtype)
        u_i = _top_eigvecs(_trace_normalized_sym(grad_score), min(rank, dim))
        report = {
            "I_old_complement_grad": 1.0,
            "I_old_complement_fallback": 1.0,
            "I_old_support_rank": 0,
            "I_candidate_rank": int(dim),
        }
    else:
        u_old, support_report = _old_support_eigvecs(
            old_sym, max(rank, int(g_rank)), int(64), int(4), float(0.0)
        )
        support_rank = int(support_report["support_rank"])
        if support_rank <= 0:
            grad_score = grad.t().matmul(grad).to(dtype=s_new.dtype)
            u_i = _top_eigvecs(_trace_normalized_sym(grad_score), min(rank, dim))
            report = {
                "I_old_complement_grad": 1.0,
                "I_old_complement_fallback": 1.0,
                "I_old_support_rank": 0,
                "I_old_support_energy": 0.0,
                "I_candidate_rank": int(dim),
            }
        else:
            u_old_float = u_old.to(dtype=torch.float32)
            grad_residual = grad - grad.matmul(u_old_float).matmul(u_old_float.t())
            grad_score = grad_residual.t().matmul(grad_residual).to(dtype=s_new.dtype)
            grad_score = _trace_normalized_sym(grad_score)
            u_i = _top_eigvecs(grad_score, min(rank, max(0, dim - support_rank)))
            u_i = u_i - u_old.matmul(u_old.t().matmul(u_i))
            report = {
                "I_old_complement_grad": 1.0,
                "I_old_support_rank": int(support_rank),
                "I_old_support_energy": float(support_report["support_energy"]),
                "I_candidate_rank": int(max(0, dim - support_rank)),
            }
    if u_i.numel() == 0:
        return (u_i, report)
    q, _ = torch.linalg.qr(u_i, mode="reduced")
    final = q[:, : min(rank, q.shape[1])].contiguous()
    final_grad_proj = grad.matmul(final.to(dtype=torch.float32))
    denom = torch.trace(new_sym).clamp_min(1e-12)
    old_denom = torch.trace(old_sym).clamp_min(1e-12)
    report.update(
        {
            "I_grad_score": float(final_grad_proj.pow(2).sum().detach().cpu().item()),
            "I_support_overlap": (
                float(
                    u_old.t()
                    .matmul(final)
                    .pow(2)
                    .sum()
                    .div(max(1, int(final.shape[1])))
                    .detach()
                    .cpu()
                    .item()
                )
                if "u_old" in locals() and int(final.shape[1]) > 0
                else 0.0
            ),
            "I_residual_pool": (
                1.0 - float(report.get("I_old_support_energy", 0.0))
                if int(report.get("I_old_support_rank", 0)) > 0
                else 1.0
            ),
            "I_grad_new_energy": float(
                torch.trace(final.t().matmul(new_sym).matmul(final))
                .div(denom)
                .detach()
                .cpu()
                .item()
            ),
            "I_grad_old_energy": (
                float(
                    torch.trace(final.t().matmul(old_sym).matmul(final))
                    .div(old_denom)
                    .detach()
                    .cpu()
                    .item()
                )
                if int(report.get("I_old_support_rank", 0)) > 0
                else 0.0
            ),
        }
    )
    return (final, report)


def _compose_loda_a(
    a_ref: torch.Tensor, u_g: torch.Tensor, u_i: torch.Tensor
) -> tuple[torch.Tensor, int, int]:
    """Pack variable-rank S followed by R into a fixed LoRA-A buffer."""
    actual_g = int(u_g.shape[1])
    actual_i = int(u_i.shape[1])
    if actual_g + actual_i > int(a_ref.shape[0]):
        raise RuntimeError(
            "LoRA A buffer has {0} rows, but needs {1} rows for S/R.".format(
                int(a_ref.shape[0]), actual_g + actual_i
            )
        )
    a = torch.zeros_like(a_ref)
    if actual_g > 0:
        a[:actual_g].copy_(u_g.t().to(device=a_ref.device, dtype=a_ref.dtype))
    if actual_i > 0:
        a[actual_g : actual_g + actual_i].copy_(
            u_i.t().to(device=a_ref.device, dtype=a_ref.dtype)
        )
    return (a, actual_g, actual_i)


def _make_loda_a_and_report(
    *,
    name: str,
    new: torch.Tensor,
    old: torch.Tensor,
    a_ref: torch.Tensor,
    g_rank: int,
    i_rank: int,
    eps: float,
    task_id: int,
    g_mode: str,
    g_old_support_rank: int,
    g_old_support_multiplier: int,
    g_old_support_energy: float,
    i_old_support_rank: int,
    g_rank_mode: str,
    g_rank_min: int,
    g_grad_candidate_multiplier: int,
    g_grad_score: str,
    g_grad_weight: float,
    g_grad_energy_weight: float,
    i_mode: str,
    i_candidate_multiplier: int,
    i_old_penalty: float,
    grad: torch.Tensor | None = None,
    g_memory: Dict[str, torch.Tensor] | None = None,
    g_evolve_momentum: float = 1.0,
    update_g_memory: bool = True,
    i_grad_weight: float = 0.7,
    i_grad_energy_weight: float = 0.3,
) -> tuple[torch.Tensor, dict]:
    """Build one layer's fixed LoRA-A basis from shared S and residual R parts."""
    eig_device = a_ref.device
    new = new.to(device=eig_device, dtype=torch.float32)
    old = old.to(device=eig_device, dtype=torch.float32)
    i_support_rank = int(64)
    u_g, g_extra_report = _shared_g_eigvecs(
        new,
        old,
        g_rank,
        str("old_grad"),
        int(128),
        int(4),
        float(0.0),
        str("fixed"),
        int(1),
        grad=grad,
        grad_refine_candidate_multiplier=int(32),
        grad_refine_score=str("weighted"),
        grad_refine_weight=float(1.0),
        grad_refine_energy_weight=float(0.0),
    )
    i_extra_report = {}
    if task_id == 0:
        u_i = torch.zeros((new.shape[0], i_rank), device=eig_device, dtype=new.dtype)
    else:
        u_i, i_extra_report = _old_complement_grad_eigvecs(
            new, old, grad, i_rank, g_rank, int(64), int(4), float(0.0)
        )
    a, actual_g_rank, actual_i_rank = _compose_loda_a(a_ref, u_g, u_i)
    denom = torch.trace(new).clamp_min(1e-12)
    eg = (
        float(
            torch.trace(u_g.t().matmul(new).matmul(u_g))
            .div(denom)
            .detach()
            .cpu()
            .item()
        )
        if actual_g_rank > 0
        else 0.0
    )
    old_denom = torch.trace(old).clamp_min(1e-12)
    eg_old = (
        float(
            torch.trace(u_g.t().matmul(old).matmul(u_g))
            .div(old_denom)
            .detach()
            .cpu()
            .item()
        )
        if actual_g_rank > 0 and task_id > 0
        else 0.0
    )
    ei_new = (
        float(
            torch.trace(u_i.t().matmul(new).matmul(u_i))
            .div(denom)
            .detach()
            .cpu()
            .item()
        )
        if actual_i_rank > 0
        else 0.0
    )
    ei_old = (
        float(
            torch.trace(u_i.t().matmul(old).matmul(u_i))
            .div(old_denom)
            .detach()
            .cpu()
            .item()
        )
        if actual_i_rank > 0 and task_id > 0
        else 0.0
    )
    rep = {
        "Enew_G": eg,
        "Eold_G": eg_old,
        "Enew_I": ei_new,
        "Eold_I": ei_old,
        "G_actual_rank": int(actual_g_rank),
        "I_actual_rank": int(actual_i_rank),
    }
    if (
        task_id > 0
        and grad is not None
        and (float(torch.trace(old).detach().cpu().item()) > 1e-12)
    ):
        u_old, _support_report = _old_support_eigvecs(
            old, max(1, int(g_rank)), int(128), int(4), float(0.0)
        )
        rep.update(_grad_support_projection_report(grad, u_old, "Grad"))
        if "attn" in str(name):
            grad_f = grad.detach()
            if grad_f.ndim == 2:
                feat_dim = int(old.shape[0])
                if grad_f.shape[0] == 3 * feat_dim:
                    chunk = feat_dim
                    for label, part in zip(
                        ("GradQ", "GradK", "GradV"), grad_f.split(chunk, dim=0)
                    ):
                        rep.update(_grad_support_projection_report(part, u_old, label))
                elif grad_f.shape[0] == 2 * feat_dim:
                    rep.update(
                        _grad_support_projection_report(
                            grad_f[:feat_dim], u_old, "GradK"
                        )
                    )
                    rep.update(
                        _grad_support_projection_report(
                            grad_f[feat_dim:], u_old, "GradV"
                        )
                    )
    rep.update(g_extra_report)
    rep.update(i_extra_report)
    return (a, rep)


@torch.no_grad()
def _assign_loda_subspaces(
    model,
    s_old: Dict[str, torch.Tensor],
    s_new: Dict[str, torch.Tensor],
    grad_new: Dict[str, torch.Tensor] | None,
    g_rank: int,
    i_rank: int,
    eps: float,
    task_id: int,
    g_mode: str = "joint",
    g_old_support_rank: int = 0,
    g_old_support_multiplier: int = 4,
    g_old_support_energy: float = 0.0,
    i_old_support_rank: int = 0,
    g_rank_mode: str = "fixed",
    g_rank_min: int = 1,
    g_grad_candidate_multiplier: int = 8,
    g_grad_score: str = "sandwich",
    g_grad_weight: float = 0.7,
    g_grad_energy_weight: float = 0.3,
    i_mode: str = "relaxed",
    i_candidate_multiplier: int = 4,
    i_old_penalty: float = 0.5,
    i_grad_weight: float = 0.7,
    i_grad_energy_weight: float = 0.3,
    g_memory: Dict[str, torch.Tensor] | None = None,
    g_evolve_momentum: float = 1.0,
    update_g_memory: bool = True,
    bridge_proj_g_rank: int | None = None,
    bridge_proj_i_rank: int | None = None,
) -> dict:
    """Assign S/R LoRA-A bases to all adapted visual modules."""
    report = {}
    for name, module in _iter_loda_attn_modules(model):
        if name not in s_new:
            continue
        new = s_new[name]
        old = s_old.get(name, torch.zeros_like(new))
        a, rep = _make_loda_a_and_report(
            name=name,
            new=new,
            old=old,
            a_ref=next(_iter_loda_attn_projection_loras(module))[2],
            g_rank=g_rank,
            i_rank=i_rank,
            eps=0.001,
            task_id=task_id,
            g_mode="old_grad",
            g_old_support_rank=128,
            g_old_support_multiplier=4,
            g_old_support_energy=0.0,
            i_old_support_rank=64,
            g_rank_mode="fixed",
            g_rank_min=1,
            g_grad_candidate_multiplier=32,
            g_grad_score="weighted",
            g_grad_weight=1.0,
            g_grad_energy_weight=0.0,
            i_mode="old_complement_grad",
            i_candidate_multiplier=4,
            i_old_penalty=1.0,
            grad=grad_new.get(name) if grad_new is not None else None,
            g_memory=g_memory,
            g_evolve_momentum=1.0,
            update_g_memory=update_g_memory,
            i_grad_weight=1.0,
            i_grad_energy_weight=0.0,
        )
        for _, _, lora_a, lora_b in _iter_loda_attn_projection_loras(module):
            lora_a.copy_(a)
            lora_b.zero_()
        module.loda_g_rank = int(rep.get("G_actual_rank", g_rank))
        module.loda_i_rank = int(rep.get("I_actual_rank", i_rank))
        report[name] = rep
    for name, module in _iter_loda_mlp_modules(model):
        if name not in s_new:
            continue
        new = s_new[name]
        old = s_old.get(name, torch.zeros_like(new))
        a, rep = _make_loda_a_and_report(
            name=name,
            new=new,
            old=old,
            a_ref=module.lora_A,
            g_rank=g_rank,
            i_rank=i_rank,
            eps=0.001,
            task_id=task_id,
            g_mode="old_grad",
            g_old_support_rank=128,
            g_old_support_multiplier=4,
            g_old_support_energy=0.0,
            i_old_support_rank=64,
            g_rank_mode="fixed",
            g_rank_min=1,
            g_grad_candidate_multiplier=32,
            g_grad_score="weighted",
            g_grad_weight=1.0,
            g_grad_energy_weight=0.0,
            i_mode="old_complement_grad",
            i_candidate_multiplier=4,
            i_old_penalty=1.0,
            grad=grad_new.get(name) if grad_new is not None else None,
            g_memory=g_memory,
            g_evolve_momentum=1.0,
            update_g_memory=update_g_memory,
            i_grad_weight=1.0,
            i_grad_energy_weight=0.0,
        )
        module.lora_A.copy_(a)
        module.loda_g_rank = int(rep.get("G_actual_rank", g_rank))
        module.loda_i_rank = int(rep.get("I_actual_rank", i_rank))
        module.lora_B.zero_()
        report[name] = rep
    for name, module in _iter_loda_bridge_proj_modules(model):
        if name not in s_new:
            continue
        new = s_new[name]
        old = s_old.get(name, torch.zeros_like(new))
        local_g_rank = int(g_rank)
        local_i_rank = int(i_rank)
        a, rep = _make_loda_a_and_report(
            name=name,
            new=new,
            old=old,
            a_ref=module.lora_A,
            g_rank=local_g_rank,
            i_rank=local_i_rank,
            eps=0.001,
            task_id=task_id,
            g_mode="old_grad",
            g_old_support_rank=128,
            g_old_support_multiplier=4,
            g_old_support_energy=0.0,
            i_old_support_rank=64,
            g_rank_mode="fixed",
            g_rank_min=1,
            g_grad_candidate_multiplier=32,
            g_grad_score="weighted",
            g_grad_weight=1.0,
            g_grad_energy_weight=0.0,
            i_mode="old_complement_grad",
            i_candidate_multiplier=4,
            i_old_penalty=1.0,
            grad=grad_new.get(name) if grad_new is not None else None,
            g_memory=g_memory,
            g_evolve_momentum=1.0,
            update_g_memory=update_g_memory,
            i_grad_weight=1.0,
            i_grad_energy_weight=0.0,
        )
        module.lora_A.copy_(a)
        module.loda_g_rank = int(rep.get("G_actual_rank", g_rank))
        module.loda_i_rank = int(rep.get("I_actual_rank", i_rank))
        module.lora_B.zero_()
        report[name] = rep
    return report


@torch.no_grad()
def _merge_loda_into_visual(
    model,
    *,
    g_response_compatible: bool = False,
    g_response_gamma: float = 1.0,
    g_response_rho: float = 1.0,
) -> dict:
    _set_loda_branch(model, "full")
    report = {}
    for name, module in _iter_loda_attn_modules(model):
        scale = float(module.scaling)
        projections = list(_iter_loda_attn_projection_loras(module))
        if not projections:
            continue
        capacity = int(projections[0][2].shape[0])
        g_rank = min(int(getattr(module, "loda_g_rank", 0) or 0), capacity)
        i_rank = min(
            int(getattr(module, "loda_i_rank", 0) or 0), max(0, capacity - g_rank)
        )
        active_rank = g_rank + i_rank
        if active_rank > 0:
            for _, weight, lora_a, lora_b in projections:
                weight.add_(
                    lora_b[:, :active_rank].matmul(lora_a[:active_rank]) * scale
                )
        if active_rank > 0:
            for _, _, _lora_a, lora_b in projections:
                lora_b[:, :active_rank].zero_()
    for name, module in _iter_loda_mlp_modules(model):
        scale = float(module.scaling)
        capacity = int(module.lora_A.shape[0])
        g_rank = min(int(getattr(module, "loda_g_rank", 0) or 0), capacity)
        i_rank = min(
            int(getattr(module, "loda_i_rank", 0) or 0), max(0, capacity - g_rank)
        )
        active_rank = g_rank + i_rank
        if active_rank > 0:
            module.weight.add_(
                module.lora_B[:, :active_rank].matmul(module.lora_A[:active_rank])
                * scale
            )
        if active_rank > 0:
            module.lora_B[:, :active_rank].zero_()
    for name, module in _iter_loda_bridge_proj_modules(model):
        scale = float(module.scaling)
        capacity = int(module.lora_A.shape[0])
        g_rank = min(int(getattr(module, "loda_g_rank", 0) or 0), capacity)
        i_rank = min(
            int(getattr(module, "loda_i_rank", 0) or 0), max(0, capacity - g_rank)
        )
        active_rank = g_rank + i_rank
        if active_rank > 0:
            module.weight.add_(
                module.lora_B[:, :active_rank].matmul(module.lora_A[:active_rank])
                * scale
            )
            module.lora_B[:, :active_rank].zero_()
    return report


@torch.no_grad()
def _mask_loda_frozen_g_grads(model, frozen_g_rank: int) -> None:
    frozen_g_rank = int(frozen_g_rank)
    if frozen_g_rank <= 0:
        return
    for _, module in _iter_loda_attn_modules(model):
        for _, _, _lora_a, lora_b in _iter_loda_attn_projection_loras(module):
            end = min(frozen_g_rank, int(lora_b.shape[1]))
            if lora_b.grad is not None:
                lora_b.grad[:, :end].zero_()
    for _, module in _iter_loda_mlp_modules(model):
        end = min(frozen_g_rank, int(module.lora_B.shape[1]))
        if module.lora_B.grad is not None:
            module.lora_B.grad[:, :end].zero_()


def _update_old_stats(
    s_old: Dict[str, torch.Tensor], s_new: Dict[str, torch.Tensor]
) -> None:
    for name, val in s_new.items():
        val_cpu = val.detach().to(device="cpu", dtype=torch.float32)
        if name not in s_old:
            s_old[name] = val_cpu.clone()
        else:
            if s_old[name].dtype != torch.float32 or s_old[name].device.type != "cpu":
                s_old[name] = s_old[name].detach().to(device="cpu", dtype=torch.float32)
            s_old[name].add_(val_cpu)


def _kd_loss_per_sample(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, tau: float
) -> torch.Tensor:
    log_p = F.log_softmax(student_logits / tau, dim=-1)
    q = F.softmax(teacher_logits / tau, dim=-1)
    return F.kl_div(log_p, q, reduction="none").sum(dim=-1) * (tau * tau)


def _kd_loss_batch_intra(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, tau: float
) -> torch.Tensor:
    """Distill sample-wise response relations for each text dimension in a batch."""
    if student_logits.shape[0] <= 1 or student_logits.shape[1] <= 0:
        return student_logits.new_tensor(0.0)
    log_p = F.log_softmax(student_logits.t() / tau, dim=-1)
    q = F.softmax(teacher_logits.t() / tau, dim=-1)
    return F.kl_div(log_p, q, reduction="none").sum(dim=-1).mean() * (tau * tau)


def _kd_confidence_weight(
    teacher_logits: torch.Tensor,
    *,
    topq: float = 1.0,
    margin: float = 0.0,
    entropy_max: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select reliable teacher samples without changing the average KD scale."""
    if teacher_logits.numel() == 0 or int(teacher_logits.shape[0]) == 0:
        empty = teacher_logits.new_zeros(int(teacher_logits.shape[0]))
        return (empty, empty.to(dtype=torch.bool), empty, empty)
    logits = teacher_logits.detach().float()
    if int(logits.shape[1]) >= 2:
        top2 = logits.topk(2, dim=-1).values
        gap = top2[:, 0] - top2[:, 1]
    else:
        gap = logits.abs().squeeze(-1)
    prob = torch.softmax(logits, dim=-1)
    entropy = -(prob * prob.clamp_min(1e-08).log()).sum(dim=-1)
    if int(logits.shape[1]) > 1:
        entropy = entropy / math.log(float(logits.shape[1]))
    else:
        entropy = entropy.zero_()
    keep = torch.ones_like(gap, dtype=torch.bool)
    if 0.0 < float(topq) < 1.0 and int(gap.numel()) > 1:
        k = max(1, int(math.ceil(float(topq) * int(gap.numel()))))
        threshold = gap.topk(k, largest=True).values[-1]
        keep = keep & (gap >= threshold)
    if float(margin) > 0.0:
        keep = keep & (gap >= float(margin))
    if float(entropy_max) < 1.0:
        keep = keep & (entropy <= float(entropy_max))
    if not bool(keep.any().item()):
        keep[gap.argmax()] = True
    weight = keep.to(dtype=teacher_logits.dtype)
    weight = weight / weight.mean().clamp_min(1e-08)
    return (
        weight,
        keep,
        gap.to(dtype=teacher_logits.dtype),
        entropy.to(dtype=teacher_logits.dtype),
    )


def _normalize_kd_logits(
    logits: torch.Tensor, mode: str, eps: float = 1e-06
) -> torch.Tensor:
    if mode == "center":
        return logits - logits.mean(dim=-1, keepdim=True)
    if mode == "zscore":
        centered = logits - logits.mean(dim=-1, keepdim=True)
        scale = (
            centered.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(float(1e-06))
        )
        return centered / scale
    return logits


@torch.no_grad()
def _build_text_topm_indices(text_ref: torch.Tensor, top_m: int) -> torch.Tensor:
    """For each class text, return its top-M nearest class-text indices."""
    text_ref = F.normalize(text_ref.float(), dim=-1)
    k = min(max(1, int(top_m)), int(text_ref.shape[0]))
    sim = text_ref.matmul(text_ref.t())
    return sim.topk(k=k, dim=1).indices


def _parse_bridge_depths(depths: str, device: torch.device) -> torch.Tensor:
    values = [float(x.strip()) for x in depths.split(",") if x.strip()]
    if not values:
        raise ValueError("--bridge-depths must contain at least one depth.")
    if min(values) < 0.0 or max(values) > 1.0:
        raise ValueError("--bridge-depths values must be in [0, 1].")
    values = sorted(set(values))
    if values[0] != 0.0 or values[-1] != 1.0:
        raise ValueError(
            "--bridge-depths must include 0 and 1 for visual/text endpoints."
        )
    return torch.tensor(values, device=device, dtype=torch.float32)


def _parse_bridge_age_mix_grid(spec: str) -> list[tuple[str, float, float, float]]:
    """Parse semicolon-separated beta_min:beta_max:tau triples."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float, float, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.replace(",", ":").split(":") if p.strip()]
        if len(parts) != 3:
            raise ValueError(
                "--bridge-age-mix-grid entries must be beta_min:beta_max:tau, got {0!r}".format(
                    raw
                )
            )
        beta_min, beta_max, tau = (float(x) for x in parts)
        if not (0.0 <= beta_min <= 1.0 and 0.0 <= beta_max <= 1.0):
            raise ValueError("--bridge-age-mix-grid beta values must be in [0, 1].")
        if tau <= 0.0:
            raise ValueError("--bridge-age-mix-grid tau must be positive.")
        label = "bmin{0:g}_bmax{1:g}_tau{2:g}".format(beta_min, beta_max, tau)
        configs.append((label, beta_min, beta_max, tau))
    return configs


def _parse_bridge_class_mix_grid(
    spec: str,
) -> list[tuple[str, float, float, float, float]]:
    """Parse semicolon-separated tau:offset:beta_min:beta_max class-mix configs."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float, float, float, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.replace(",", ":").split(":") if p.strip()]
        if len(parts) not in (2, 4):
            raise ValueError(
                "--bridge-class-mix-grid entries must be tau:offset or tau:offset:beta_min:beta_max, got {0!r}".format(
                    raw
                )
            )
        tau = float(parts[0])
        offset = float(parts[1])
        beta_min = float(parts[2]) if len(parts) == 4 else 0.0
        beta_max = float(parts[3]) if len(parts) == 4 else 1.0
        if tau <= 0.0:
            raise ValueError("--bridge-class-mix-grid tau must be positive.")
        if not 0.0 <= beta_min <= beta_max <= 1.0:
            raise ValueError(
                "--bridge-class-mix-grid beta range must satisfy 0 <= min <= max <= 1."
            )
        label = "tau{0:g}_off{1:g}_b{2:g}-{3:g}".format(tau, offset, beta_min, beta_max)
        configs.append((label, tau, offset, beta_min, beta_max))
    return configs


def _parse_bridge_prior_grid(spec: str) -> list[tuple[str, float, float]]:
    """Parse semicolon-separated beta:smooth pairs for bridge-depth priors."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.replace(",", ":").split(":") if p.strip()]
        if len(parts) != 2:
            raise ValueError(
                "--bridge-prior-grid entries must be beta:smooth pairs, got {0!r}".format(
                    raw
                )
            )
        beta, smooth = (float(x) for x in parts)
        if beta <= 0.0:
            raise ValueError("--bridge-prior-grid beta must be positive.")
        if not 0.0 <= smooth <= 1.0:
            raise ValueError("--bridge-prior-grid smooth must be in [0, 1].")
        label = "beta{0:g}_smooth{1:g}".format(beta, smooth)
        configs.append((label, beta, smooth))
    return configs


def _parse_bridge_subset_grid(spec: str) -> list[int]:
    """Parse comma/semicolon-separated bridge subset sizes for post-hoc Kh sweeps."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    values: list[int] = []
    for raw in spec.replace(";", ",").split(","):
        raw = raw.strip()
        if not raw:
            continue
        kh = int(raw)
        if kh < 2:
            raise ValueError("--bridge-subset-grid values must be >= 2.")
        if kh not in values:
            values.append(kh)
    return values


def _parse_bridge_temp_grid(spec: str) -> list[tuple[str, float, float]]:
    """Parse semicolon-separated eta_v[:power] entries for bridge logit calibration."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.replace(",", ":").split(":") if p.strip()]
        if len(parts) not in (1, 2):
            raise ValueError(
                "--bridge-temp-grid entries must be eta_v or eta_v:power, got {0!r}".format(
                    raw
                )
            )
        eta_v = float(parts[0])
        power = float(parts[1]) if len(parts) == 2 else 1.0
        if eta_v <= 0.0:
            raise ValueError("--bridge-temp-grid eta_v must be positive.")
        if power <= 0.0:
            raise ValueError("--bridge-temp-grid power must be positive.")
        label = "eta{0:g}_p{1:g}".format(eta_v, power)
        configs.append((label, eta_v, power))
    return configs


def _parse_bridge_visual_bias_grid(spec: str) -> list[tuple[str, float]]:
    """Parse semicolon-separated visual-side prior bias values."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        bias = float(raw)
        configs.append(("vb{0:g}".format(bias), bias))
    return configs


def _parse_bridge_visual_age_bias_grid(spec: str) -> list[tuple[str, float, float]]:
    """Parse semicolon-separated base[:slope] visual-depth bias entries."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.replace(",", ":").split(":") if p.strip()]
        if len(parts) not in (1, 2):
            raise ValueError(
                "--bridge-visual-age-bias-grid entries must be base or base:slope, got {0!r}".format(
                    raw
                )
            )
        base = float(parts[0])
        slope = float(parts[1]) if len(parts) == 2 else 0.0
        label = "vba{0:g}s{1:g}".format(base, slope)
        configs.append((label, base, slope))
    return configs


def _parse_bridge_age_bias_grid(spec: str) -> list[tuple[str, float]]:
    """Parse semicolon-separated class-age log-bias values for prediction calibration."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        gamma = float(raw)
        configs.append(("agebias{0:g}".format(gamma), gamma))
    return configs


def _parse_bridge_age_cap_bias_grid(spec: str) -> list[tuple[str, float, float]]:
    """Parse semicolon-separated gamma[:cap] values for capped class-age log-bias."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(":")
        gamma = float(parts[0])
        cap = float(parts[1]) if len(parts) > 1 and parts[1].strip() else 4.0
        configs.append(("agecap{0:g}c{1:g}".format(gamma, cap), gamma, cap))
    return configs


def _parse_bridge_old_bias_grid(spec: str) -> list[tuple[str, float]]:
    """Parse semicolon-separated old-vs-current log-bias values for prediction calibration."""
    spec = str(spec or "").strip()
    if not spec:
        return []
    configs: list[tuple[str, float]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        gamma = float(raw)
        configs.append(("oldbias{0:g}".format(gamma), gamma))
    return configs


def _apply_bridge_visual_bias(
    prior: torch.Tensor, alphas: torch.Tensor, bias: float
) -> torch.Tensor:
    """Shift bridge depth priors toward visual side (alpha=0) while keeping all depths."""
    if abs(float(bias)) < 1e-12:
        return prior
    visual_depth = (1.0 - alphas.to(device=prior.device, dtype=prior.dtype)).view(1, -1)
    logits = prior.clamp_min(1e-12).log() + float(bias) * visual_depth
    return torch.softmax(logits, dim=-1)


def _apply_bridge_visual_age_bias(
    prior: torch.Tensor,
    alphas: torch.Tensor,
    class_age: torch.Tensor,
    base: float,
    slope: float,
) -> torch.Tensor:
    """Shift depth priors toward visual side with a class-age-dependent strength."""
    visual_depth = (1.0 - alphas.to(device=prior.device, dtype=prior.dtype)).view(1, -1)
    age = class_age.to(device=prior.device, dtype=prior.dtype).view(-1, 1)
    bias = float(base) + float(slope) * age
    logits = prior.clamp_min(1e-12).log() + bias * visual_depth
    return torch.softmax(logits, dim=-1)


def _bridge_depth_logit_weight(
    alphas: torch.Tensor, eta_v: float, power: float
) -> torch.Tensor:
    """Return depth-wise scale multipliers for eta(alpha)=eta_v^((1-alpha)^power)."""
    depth = (1.0 - alphas.float()).clamp(0.0, 1.0).pow(float(power))
    correction = torch.full_like(depth, float(eta_v)).pow(depth)
    return correction.clamp_min(1e-06).reciprocal()


def _parse_unit_depths(
    depths: str, device: torch.device, arg_name: str
) -> torch.Tensor:
    values = [float(x.strip()) for x in "0.25,0.5,0.75".split(",") if x.strip()]
    if not values:
        raise ValueError("--{0} must contain at least one depth.".format("btc-depths"))
    if min(values) < 0.0 or max(values) > 1.0:
        raise ValueError("--{0} values must be in [0, 1].".format("btc-depths"))
    return torch.tensor(sorted(set(values)), device=device, dtype=torch.float32)


def _slerp_bridge_bank(
    visual_proto: torch.Tensor, text_proto: torch.Tensor, alphas: torch.Tensor
) -> torch.Tensor:
    """Return K x C x D normalized geodesic bridge prototypes."""
    visual_proto = F.normalize(visual_proto.float(), dim=-1)
    text_proto = F.normalize(text_proto.float(), dim=-1)
    alphas = alphas.to(device=visual_proto.device, dtype=visual_proto.dtype)
    dot = (visual_proto * text_proto).sum(dim=-1).clamp(-0.9995, 0.9995)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta).clamp_min(1e-06)
    a = alphas.view(-1, 1)
    coeff_v = torch.sin((1.0 - a) * theta.view(1, -1)) / sin_theta.view(1, -1)
    coeff_t = torch.sin(a * theta.view(1, -1)) / sin_theta.view(1, -1)
    bridge = coeff_v.unsqueeze(-1) * visual_proto.unsqueeze(0) + coeff_t.unsqueeze(
        -1
    ) * text_proto.unsqueeze(0)
    return F.normalize(bridge, dim=-1)


@torch.no_grad()
def _compute_task_visual_prototypes(
    *,
    model,
    loader: DataLoader,
    device: torch.device,
    block_start: int,
    num_classes: int,
    branch: str,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    _set_loda_branch(model, branch)
    sums = None
    counts = torch.zeros(num_classes, device=device, dtype=torch.float32)
    for inputs, targets, *_rest in loader:
        inputs = inputs.to(device)
        targets = targets.to(device).long()
        y = targets - int(block_start)
        feats = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
        if sums is None:
            sums = torch.zeros(
                num_classes, feats.shape[-1], device=device, dtype=torch.float32
            )
        valid = (y >= 0) & (y < num_classes)
        if valid.any():
            sums.index_add_(0, y[valid], feats[valid])
            counts.index_add_(
                0, y[valid], torch.ones_like(y[valid], dtype=torch.float32)
            )
    if sums is None:
        raise RuntimeError("No samples found while computing task visual prototypes.")
    proto = sums / counts.clamp_min(1.0).unsqueeze(-1)
    if (counts == 0).any():
        proto[counts == 0] = 0.0
    if was_training:
        model.train()
    return F.normalize(proto, dim=-1)


def _bridge_losses_per_depth(
    *,
    image: torch.Tensor,
    text_proto: torch.Tensor,
    visual_proto: torch.Tensor,
    targets_local: torch.Tensor,
    alphas: torch.Tensor,
    scale: torch.Tensor,
    depth_logit_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    bridge = _slerp_bridge_bank(visual_proto, text_proto, alphas)
    logits = scale.float() * torch.einsum("bd,kcd->bkc", image.float(), bridge)
    losses = [
        F.cross_entropy(logits[:, depth_idx, :], targets_local, reduction="none")
        for depth_idx in range(int(alphas.numel()))
    ]
    return torch.stack(losses, dim=1)


def _bridge_losses_per_depth_from_logits(
    logits: torch.Tensor, targets_local: torch.Tensor
) -> torch.Tensor:
    losses = [
        F.cross_entropy(logits[:, depth_idx, :], targets_local, reduction="none")
        for depth_idx in range(int(logits.shape[1]))
    ]
    return torch.stack(losses, dim=1)


def _prior_from_depth_loss(
    avg_loss: torch.Tensor, beta: float, smooth: float
) -> torch.Tensor:
    prior = F.softmax(-avg_loss / max(float(beta), 1e-06), dim=-1)
    if smooth > 0:
        prior = (1.0 - float(smooth)) * prior + float(smooth) / float(
            avg_loss.shape[-1]
        )
    return prior


@torch.no_grad()
def _compute_bridge_depth_loss_seen_global(
    *,
    model,
    loader: DataLoader,
    tokens_seen: torch.Tensor,
    prompt_seen: torch.Tensor | None,
    prompt_seen_base: torch.Tensor | None,
    prompt_seen_init_feat: torch.Tensor | None,
    prompt_residual_scale: float,
    visual_proto_seen: torch.Tensor,
    device: torch.device,
    block_start: int,
    block_end: int,
    alphas: torch.Tensor,
    branch: str,
    depth_logit_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    _set_loda_branch(model, branch)
    text_seen = _encode_text_tokens_eval(model, tokens_seen, None, None, None, 1.0)
    num_current = int(block_end - block_start)
    loss_sum = torch.zeros(
        num_current, int(alphas.numel()), device=device, dtype=torch.float32
    )
    counts = torch.zeros(num_current, device=device, dtype=torch.float32)
    scale = model.model.logit_scale.exp()
    for inputs, targets, *_rest in loader:
        inputs = inputs.to(device)
        targets_seen = targets.to(device).long()
        y_local = targets_seen - int(block_start)
        image = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
        losses = _bridge_losses_per_depth(
            image=image,
            text_proto=text_seen,
            visual_proto=visual_proto_seen,
            targets_local=targets_seen,
            alphas=alphas,
            scale=scale,
            depth_logit_weight=None,
        )
        valid = (y_local >= 0) & (y_local < num_current)
        if valid.any():
            loss_sum.index_add_(0, y_local[valid], losses[valid])
            counts.index_add_(
                0, y_local[valid], torch.ones_like(y_local[valid], dtype=torch.float32)
            )
    avg_loss = loss_sum / counts.clamp_min(1.0).unsqueeze(-1)
    if was_training:
        model.train()
    return avg_loss


@torch.no_grad()
def _compute_bridge_depth_loss_seen_global_multi(
    *,
    model,
    loader: DataLoader,
    tokens_seen: torch.Tensor,
    prompt_seen: torch.Tensor | None,
    prompt_seen_base: torch.Tensor | None,
    prompt_seen_init_feat: torch.Tensor | None,
    prompt_residual_scale: float,
    visual_proto_seen: torch.Tensor,
    device: torch.device,
    block_start: int,
    block_end: int,
    alphas: torch.Tensor,
    branch: str,
    depth_logit_weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    was_training = model.training
    model.eval()
    _set_loda_branch(model, branch)
    text_seen = _encode_text_tokens_eval(model, tokens_seen, None, None, None, 1.0)
    bridge = _slerp_bridge_bank(visual_proto_seen, text_seen, alphas)
    num_current = int(block_end - block_start)
    num_depths = int(alphas.numel())
    loss_sum = {
        label: torch.zeros(num_current, num_depths, device=device, dtype=torch.float32)
        for label in depth_logit_weights
    }
    counts = torch.zeros(num_current, device=device, dtype=torch.float32)
    scale = model.model.logit_scale.exp()
    weights = {
        label: weight.to(device=device, dtype=torch.float32).view(1, -1, 1)
        for label, weight in depth_logit_weights.items()
    }
    for inputs, targets, *_rest in loader:
        inputs = inputs.to(device)
        targets_seen = targets.to(device).long()
        y_local = targets_seen - int(block_start)
        image = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
        base_logits = scale.float() * torch.einsum("bd,kcd->bkc", image, bridge)
        valid = (y_local >= 0) & (y_local < num_current)
        if valid.any():
            counts.index_add_(
                0, y_local[valid], torch.ones_like(y_local[valid], dtype=torch.float32)
            )
            for label, weight in weights.items():
                losses = _bridge_losses_per_depth_from_logits(
                    base_logits * weight, targets_seen
                )
                loss_sum[label].index_add_(0, y_local[valid], losses[valid])
    avg_loss = {
        label: value / counts.clamp_min(1.0).unsqueeze(-1)
        for label, value in loss_sum.items()
    }
    if was_training:
        model.train()
    return avg_loss


@torch.no_grad()
def _compute_bridge_depth_loss_from_prototypes(
    *,
    model,
    tokens_seen: torch.Tensor,
    prompt_seen: torch.Tensor | None,
    prompt_seen_base: torch.Tensor | None,
    prompt_seen_init_feat: torch.Tensor | None,
    prompt_residual_scale: float,
    visual_proto_seen: torch.Tensor,
    alphas: torch.Tensor,
    depth_logit_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    text_seen = _encode_text_tokens_eval(model, tokens_seen, None, None, None, 1.0)
    image = F.normalize(visual_proto_seen.float(), dim=-1)
    targets = torch.arange(image.shape[0], device=image.device, dtype=torch.long)
    losses = _bridge_losses_per_depth(
        image=image,
        text_proto=text_seen,
        visual_proto=visual_proto_seen,
        targets_local=targets,
        alphas=alphas,
        scale=model.model.logit_scale.exp(),
        depth_logit_weight=None,
    )
    return losses


@torch.no_grad()
def _compute_bridge_depth_loss_from_prototypes_multi(
    *,
    model,
    tokens_seen: torch.Tensor,
    prompt_seen: torch.Tensor | None,
    prompt_seen_base: torch.Tensor | None,
    prompt_seen_init_feat: torch.Tensor | None,
    prompt_residual_scale: float,
    visual_proto_seen: torch.Tensor,
    alphas: torch.Tensor,
    depth_logit_weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    text_seen = _encode_text_tokens(model, tokens_seen, None, None, None, 1.0)
    image = F.normalize(visual_proto_seen.float(), dim=-1)
    bridge = _slerp_bridge_bank(visual_proto_seen, text_seen, alphas)
    base_logits = model.model.logit_scale.exp().float() * torch.einsum(
        "bd,kcd->bkc", image, bridge
    )
    targets = torch.arange(image.shape[0], device=image.device, dtype=torch.long)
    return {
        label: _bridge_losses_per_depth_from_logits(
            base_logits
            * weight.to(device=image.device, dtype=base_logits.dtype).view(1, -1, 1),
            targets,
        )
        for label, weight in depth_logit_weights.items()
    }


@torch.no_grad()
def _eval_bridge_cil(
    *,
    model,
    eval_dataset,
    tokens_all: torch.Tensor,
    eval_tokens_all: torch.Tensor | None,
    prompt_seen: torch.Tensor | None,
    prompt_seen_init_feat: torch.Tensor | None,
    prompt_residual_scale: float,
    class_order: Sequence[int],
    visual_proto_bank: torch.Tensor,
    depth_prior_bank: torch.Tensor,
    alphas: torch.Tensor,
    task_id: int,
    cfg,
    device: torch.device,
    age_mix_configs: Sequence[tuple[str, float, float, float]] | None = None,
    class_mix_configs: Sequence[tuple[str, float, float, float, float]] | None = None,
    visual_bias_configs: Sequence[tuple[str, float]] | None = None,
    visual_age_bias_configs: Sequence[tuple[str, float, float]] | None = None,
    age_bias_configs: Sequence[tuple[str, float]] | None = None,
    age_cap_bias_configs: Sequence[tuple[str, float, float]] | None = None,
    old_bias_configs: Sequence[tuple[str, float]] | None = None,
    prior_grid_banks: dict[str, torch.Tensor] | None = None,
    temp_grid_banks: dict[str, torch.Tensor] | None = None,
    temp_grid_weights: dict[str, torch.Tensor] | None = None,
    subset_sizes: Sequence[int] | None = None,
) -> dict:
    model.eval()
    _set_loda_branch(model, "full")
    num_classes_eval = _seen_class_count(cfg, task_id)
    loader = DataLoader(
        eval_dataset[: task_id + 1],
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
    )
    idx_seen = torch.as_tensor(
        class_order[:num_classes_eval], device=device, dtype=torch.long
    )
    tokens_seen = _select_class_tokens(tokens_all, idx_seen)
    eval_tokens_seen = (
        _select_class_tokens(eval_tokens_all, idx_seen)
        if eval_tokens_all is not None
        else tokens_seen
    )
    prompt_seen_base = None
    text = _encode_text_tokens_eval(model, eval_tokens_seen, None, None, None, 1.0)
    visual = visual_proto_bank[:num_classes_eval].to(device=device, dtype=text.dtype)
    prior = depth_prior_bank[:num_classes_eval].to(device=device, dtype=text.dtype)
    prior_grid_banks = dict(prior_grid_banks or {})
    prior_grid = {
        label: bank[:num_classes_eval].to(device=device, dtype=text.dtype)
        for label, bank in prior_grid_banks.items()
    }
    temp_grid_banks = dict(temp_grid_banks or {})
    temp_grid_weights = dict(temp_grid_weights or {})
    temp_grid = {
        label: bank[:num_classes_eval].to(device=device, dtype=text.dtype)
        for label, bank in temp_grid_banks.items()
    }
    temp_weights = {
        label: temp_grid_weights.get(label, torch.ones_like(alphas)).to(
            device=device, dtype=text.dtype
        )
        for label in temp_grid
    }
    bridge = _slerp_bridge_bank(visual, text, alphas)
    scale = model.model.logit_scale.exp()
    age_mix_configs = list(age_mix_configs or [])
    class_mix_configs = list(class_mix_configs or [])
    visual_bias_configs = list(visual_bias_configs or [])
    visual_age_bias_configs = list(visual_age_bias_configs or [])
    age_bias_configs = list(age_bias_configs or [])
    age_cap_bias_configs = list(age_cap_bias_configs or [])
    old_bias_configs = list(old_bias_configs or [])
    subset_sizes = list(subset_sizes or [])
    subset_indices: dict[str, torch.Tensor] = {}
    if subset_sizes:
        num_depths = int(alphas.numel())
        for kh in subset_sizes:
            if int(kh) > num_depths:
                raise ValueError(
                    "bridge subset Kh={0} exceeds available depths={1}.".format(
                        kh, num_depths
                    )
                )
            raw_idx = (
                torch.linspace(
                    0, num_depths - 1, steps=int(kh), device=device, dtype=torch.float32
                )
                .round()
                .to(dtype=torch.long)
            )
            raw_idx[0] = 0
            raw_idx[-1] = num_depths - 1
            if int(torch.unique(raw_idx).numel()) != int(kh):
                raise ValueError(
                    "bridge subset Kh={0} produced duplicate depth indices.".format(kh)
                )
            subset_indices["kh{0}".format(int(kh))] = raw_idx
    visual_bias_priors = {
        label: _apply_bridge_visual_bias(prior, alphas, bias)
        for label, bias in visual_bias_configs
    }
    class_task_ids = torch.zeros(num_classes_eval, device=device, dtype=torch.long)
    if int(cfg.initial_increment) < num_classes_eval:
        tail = torch.arange(
            num_classes_eval - int(cfg.initial_increment),
            device=device,
            dtype=torch.long,
        )
        class_task_ids[int(cfg.initial_increment) :] = 1 + tail // int(cfg.increment)
    class_age = (int(task_id) - class_task_ids).clamp_min(0).to(dtype=text.dtype)
    old_class_mask = (class_task_ids < int(task_id)).to(dtype=text.dtype)
    visual_age_bias_priors = {
        label: _apply_bridge_visual_age_bias(prior, alphas, class_age, base, slope)
        for label, base, slope in visual_age_bias_configs
    }
    age_mix_beta: dict[str, torch.Tensor] = {}
    for label, beta_min, beta_max, tau in age_mix_configs:
        beta = float(beta_min) + (float(beta_max) - float(beta_min)) * torch.exp(
            -class_age / float(tau)
        )
        age_mix_beta[label] = beta.clamp(0.0, 1.0)
    class_mix_beta: dict[str, torch.Tensor] = {}
    class_mix_diag: dict[str, dict] = {}
    prior_class_mix_configs = [
        ("{0}__{1}".format(prior_label, mix_label), prior_label, mix_label)
        for prior_label in prior_grid
        for mix_label, *_ in class_mix_configs
    ]
    prior_class_mix_beta: dict[str, torch.Tensor] = {}
    prior_class_mix_diag: dict[str, dict] = {}
    subset_prior_configs = [
        ("{0}__{1}".format(kh_label, prior_label), kh_label, prior_label)
        for kh_label in subset_indices
        for prior_label in prior_grid
    ]
    subset_prior_class_mix_configs = [
        (
            "{0}__{1}__{2}".format(kh_label, prior_label, mix_label),
            kh_label,
            prior_label,
            mix_label,
        )
        for kh_label in subset_indices
        for prior_label in prior_grid
        for mix_label, *_ in class_mix_configs
    ]
    subset_prior_class_mix_beta: dict[str, torch.Tensor] = {}
    subset_prior_class_mix_diag: dict[str, dict] = {}
    if class_mix_configs:
        proto_text_logits = scale * visual.float().matmul(text.float().t())
        proto_text_logp = torch.log_softmax(proto_text_logits, dim=-1)
        proto_bridge_logits = scale * torch.einsum(
            "cd,ked->cke", visual.float(), bridge.float()
        )
        proto_bridge_prob = torch.softmax(proto_bridge_logits, dim=-1)
        proto_bridge_score = (proto_bridge_prob * prior.t().unsqueeze(0).float()).sum(
            dim=1
        )
        proto_bridge_logp = proto_bridge_score.clamp_min(1e-08).log()
        eye = torch.eye(num_classes_eval, device=device, dtype=torch.bool)
        text_self = proto_text_logp.diagonal()
        bridge_self = proto_bridge_logp.diagonal()
        text_other = proto_text_logp.masked_fill(eye, -1000000000.0).max(dim=1).values
        bridge_other = (
            proto_bridge_logp.masked_fill(eye, -1000000000.0).max(dim=1).values
        )
        text_margin = text_self - text_other
        bridge_margin = bridge_self - bridge_other
        margin_delta = bridge_margin - text_margin
        for label, tau, offset, beta_min, beta_max in class_mix_configs:
            raw_beta = torch.sigmoid((margin_delta - float(offset)) / float(tau))
            beta = float(beta_min) + (float(beta_max) - float(beta_min)) * raw_beta
            beta = beta.clamp(0.0, 1.0)
            class_mix_beta[label] = beta
            class_mix_diag[label] = {
                "tau": float(tau),
                "offset": float(offset),
                "beta_min": float(beta_min),
                "beta_max": float(beta_max),
                "beta_mean": float(beta.mean().item()),
                "beta_std": (
                    float(beta.std(unbiased=False).item()) if beta.numel() > 1 else 0.0
                ),
                "margin_delta_mean": float(margin_delta.mean().item()),
            }
        for prior_label, grid_prior in prior_grid.items():
            grid_proto_bridge_score = (
                proto_bridge_prob * grid_prior.t().unsqueeze(0).float()
            ).sum(dim=1)
            grid_proto_bridge_logp = grid_proto_bridge_score.clamp_min(1e-08).log()
            grid_bridge_self = grid_proto_bridge_logp.diagonal()
            grid_bridge_other = (
                grid_proto_bridge_logp.masked_fill(eye, -1000000000.0).max(dim=1).values
            )
            grid_margin_delta = grid_bridge_self - grid_bridge_other - text_margin
            for mix_label, tau, offset, beta_min, beta_max in class_mix_configs:
                label = "{0}__{1}".format(prior_label, mix_label)
                raw_beta = torch.sigmoid(
                    (grid_margin_delta - float(offset)) / float(tau)
                )
                beta = float(beta_min) + (float(beta_max) - float(beta_min)) * raw_beta
                beta = beta.clamp(0.0, 1.0)
                prior_class_mix_beta[label] = beta
                prior_class_mix_diag[label] = {
                    "prior_label": prior_label,
                    "mix_label": mix_label,
                    "tau": float(tau),
                    "offset": float(offset),
                    "beta_min": float(beta_min),
                    "beta_max": float(beta_max),
                    "beta_mean": float(beta.mean().item()),
                    "beta_std": (
                        float(beta.std(unbiased=False).item())
                        if beta.numel() > 1
                        else 0.0
                    ),
                    "margin_delta_mean": float(grid_margin_delta.mean().item()),
                }
        for kh_label, depth_idx in subset_indices.items():
            for prior_label, grid_prior in prior_grid.items():
                sub_prior = grid_prior.index_select(1, depth_idx)
                sub_prior = sub_prior / sub_prior.sum(dim=1, keepdim=True).clamp_min(
                    1e-08
                )
                sub_proto_prob = proto_bridge_prob.index_select(1, depth_idx)
                sub_proto_bridge_score = (
                    sub_proto_prob * sub_prior.t().unsqueeze(0).float()
                ).sum(dim=1)
                sub_proto_bridge_logp = sub_proto_bridge_score.clamp_min(1e-08).log()
                sub_bridge_self = sub_proto_bridge_logp.diagonal()
                sub_bridge_other = (
                    sub_proto_bridge_logp.masked_fill(eye, -1000000000.0)
                    .max(dim=1)
                    .values
                )
                sub_margin_delta = sub_bridge_self - sub_bridge_other - text_margin
                for mix_label, tau, offset, beta_min, beta_max in class_mix_configs:
                    label = "{0}__{1}__{2}".format(kh_label, prior_label, mix_label)
                    raw_beta = torch.sigmoid(
                        (sub_margin_delta - float(offset)) / float(tau)
                    )
                    beta = (
                        float(beta_min) + (float(beta_max) - float(beta_min)) * raw_beta
                    )
                    beta = beta.clamp(0.0, 1.0)
                    subset_prior_class_mix_beta[label] = beta
                    subset_prior_class_mix_diag[label] = {
                        "kh_label": kh_label,
                        "prior_label": prior_label,
                        "mix_label": mix_label,
                        "tau": float(tau),
                        "offset": float(offset),
                        "beta_min": float(beta_min),
                        "beta_max": float(beta_max),
                        "beta_mean": float(beta.mean().item()),
                        "beta_std": (
                            float(beta.std(unbiased=False).item())
                            if beta.numel() > 1
                            else 0.0
                        ),
                        "margin_delta_mean": float(sub_margin_delta.mean().item()),
                    }
    total_correct, total_seen = (0, 0)
    correct_by_task: dict[int, int] = {}
    total_by_task: dict[int, int] = {}
    mix_total_correct: dict[str, int] = {label: 0 for label, *_ in age_mix_configs}
    mix_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, *_ in age_mix_configs
    }
    mix_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, *_ in age_mix_configs
    }
    class_mix_total_correct: dict[str, int] = {
        label: 0 for label, *_ in class_mix_configs
    }
    class_mix_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, *_ in class_mix_configs
    }
    class_mix_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, *_ in class_mix_configs
    }
    prior_class_mix_total_correct: dict[str, int] = {
        label: 0 for label, _, _ in prior_class_mix_configs
    }
    prior_class_mix_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _ in prior_class_mix_configs
    }
    prior_class_mix_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _ in prior_class_mix_configs
    }
    class_mix_age_configs = [
        ("{0}_age{1}".format(mix_label, age_label), mix_label, age_label, float(gamma))
        for mix_label, *_ in class_mix_configs
        for age_label, gamma in age_bias_configs
    ]
    class_mix_age_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _ in class_mix_age_configs
    }
    class_mix_age_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in class_mix_age_configs
    }
    class_mix_age_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in class_mix_age_configs
    }
    prior_total_correct: dict[str, int] = {label: 0 for label in prior_grid}
    prior_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label in prior_grid
    }
    prior_total_by_task: dict[str, dict[int, int]] = {label: {} for label in prior_grid}
    subset_prior_total_correct: dict[str, int] = {
        label: 0 for label, _, _ in subset_prior_configs
    }
    subset_prior_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _ in subset_prior_configs
    }
    subset_prior_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _ in subset_prior_configs
    }
    subset_prior_class_mix_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _ in subset_prior_class_mix_configs
    }
    subset_prior_class_mix_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in subset_prior_class_mix_configs
    }
    subset_prior_class_mix_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in subset_prior_class_mix_configs
    }
    prior_age_configs = [
        (
            "{0}_age{1}".format(prior_label, age_label),
            prior_label,
            age_label,
            float(gamma),
        )
        for prior_label in prior_grid
        for age_label, gamma in age_bias_configs
    ]
    prior_age_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _ in prior_age_configs
    }
    prior_age_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in prior_age_configs
    }
    prior_age_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in prior_age_configs
    }
    temp_total_correct: dict[str, int] = {label: 0 for label in temp_grid}
    temp_correct_by_task: dict[str, dict[int, int]] = {label: {} for label in temp_grid}
    temp_total_by_task: dict[str, dict[int, int]] = {label: {} for label in temp_grid}
    visual_bias_total_correct: dict[str, int] = {
        label: 0 for label, _ in visual_bias_configs
    }
    visual_bias_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _ in visual_bias_configs
    }
    visual_bias_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _ in visual_bias_configs
    }
    visual_age_bias_total_correct: dict[str, int] = {
        label: 0 for label, _, _ in visual_age_bias_configs
    }
    visual_age_bias_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _ in visual_age_bias_configs
    }
    visual_age_bias_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _ in visual_age_bias_configs
    }
    visual_bias_age_configs = [
        (
            "{0}_age{1}".format(visual_label, age_label),
            visual_label,
            age_label,
            float(gamma),
        )
        for visual_label, _ in visual_bias_configs
        for age_label, gamma in age_bias_configs
    ]
    visual_bias_age_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _ in visual_bias_age_configs
    }
    visual_bias_age_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in visual_bias_age_configs
    }
    visual_bias_age_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in visual_bias_age_configs
    }
    visual_bias_age_cap_configs = [
        (
            "{0}_agecap{1}".format(visual_label, age_label),
            visual_label,
            age_label,
            float(gamma),
            float(cap),
        )
        for visual_label, _ in visual_bias_configs
        for age_label, gamma, cap in age_cap_bias_configs
    ]
    visual_bias_age_cap_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _, _ in visual_bias_age_cap_configs
    }
    visual_bias_age_cap_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _, _ in visual_bias_age_cap_configs
    }
    visual_bias_age_cap_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _, _ in visual_bias_age_cap_configs
    }
    visual_bias_old_configs = [
        (
            "{0}_old{1}".format(visual_label, old_label),
            visual_label,
            old_label,
            float(gamma),
        )
        for visual_label, _ in visual_bias_configs
        for old_label, gamma in old_bias_configs
    ]
    visual_bias_old_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _ in visual_bias_old_configs
    }
    visual_bias_old_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in visual_bias_old_configs
    }
    visual_bias_old_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in visual_bias_old_configs
    }
    age_bias_total_correct: dict[str, int] = {label: 0 for label, _ in age_bias_configs}
    age_bias_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _ in age_bias_configs
    }
    age_bias_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _ in age_bias_configs
    }
    old_bias_total_correct: dict[str, int] = {label: 0 for label, _ in old_bias_configs}
    old_bias_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _ in old_bias_configs
    }
    old_bias_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _ in old_bias_configs
    }
    prior_old_configs = [
        (
            "{0}_old{1}".format(prior_label, old_label),
            prior_label,
            old_label,
            float(gamma),
        )
        for prior_label in prior_grid
        for old_label, gamma in old_bias_configs
    ]
    prior_old_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _ in prior_old_configs
    }
    prior_old_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in prior_old_configs
    }
    prior_old_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in prior_old_configs
    }
    class_mix_old_configs = [
        ("{0}_old{1}".format(mix_label, old_label), mix_label, old_label, float(gamma))
        for mix_label, *_ in class_mix_configs
        for old_label, gamma in old_bias_configs
    ]
    class_mix_old_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _ in class_mix_old_configs
    }
    class_mix_old_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in class_mix_old_configs
    }
    class_mix_old_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _ in class_mix_old_configs
    }
    class_mix_age_old_configs = [
        (
            "{0}_age{1}_old{2}".format(mix_label, age_label, old_label),
            mix_label,
            age_label,
            float(age_gamma),
            old_label,
            float(old_gamma),
        )
        for mix_label, *_ in class_mix_configs
        for age_label, age_gamma in age_bias_configs
        for old_label, old_gamma in old_bias_configs
    ]
    class_mix_age_old_total_correct: dict[str, int] = {
        label: 0 for label, _, _, _, _, _ in class_mix_age_old_configs
    }
    class_mix_age_old_correct_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _, _, _ in class_mix_age_old_configs
    }
    class_mix_age_old_total_by_task: dict[str, dict[int, int]] = {
        label: {} for label, _, _, _, _, _ in class_mix_age_old_configs
    }
    for inputs, targets, task_ids in loader:
        inputs = inputs.to(device)
        targets = targets.to(device).long()
        task_ids = task_ids.to(device).long()
        image = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
        logits = scale * torch.einsum("bd,kcd->bkc", image, bridge)
        probs = torch.softmax(logits, dim=-1)
        scores = (probs * prior.t().unsqueeze(0)).sum(dim=1)
        preds = scores.argmax(dim=1)
        correct = preds.eq(targets)
        prior_correct_by_label = {}
        prior_scores_by_label = {}
        for label, grid_prior in prior_grid.items():
            grid_scores = (probs * grid_prior.t().unsqueeze(0)).sum(dim=1)
            prior_scores_by_label[label] = grid_scores
            grid_correct = grid_scores.argmax(dim=1).eq(targets)
            prior_correct_by_label[label] = grid_correct
            prior_total_correct[label] += int(grid_correct.sum().item())
        subset_prior_correct_by_label = {}
        subset_prior_scores_by_label = {}
        for label, kh_label, prior_label in subset_prior_configs:
            depth_idx = subset_indices[kh_label]
            grid_prior = prior_grid[prior_label]
            sub_prior = grid_prior.index_select(1, depth_idx)
            sub_prior = sub_prior / sub_prior.sum(dim=1, keepdim=True).clamp_min(1e-08)
            sub_probs = probs.index_select(1, depth_idx)
            sub_scores = (sub_probs * sub_prior.t().unsqueeze(0)).sum(dim=1)
            subset_prior_scores_by_label[label] = sub_scores
            sub_correct = sub_scores.argmax(dim=1).eq(targets)
            subset_prior_correct_by_label[label] = sub_correct
            subset_prior_total_correct[label] += int(sub_correct.sum().item())
        if prior_age_configs:
            prior_age_correct_by_label = {}
            age_bias = class_age.view(1, -1)
            for label, prior_label, _age_label, gamma in prior_age_configs:
                biased_scores = (
                    prior_scores_by_label[prior_label].clamp_min(1e-08).log()
                    + gamma * age_bias
                )
                prior_age_correct = biased_scores.argmax(dim=1).eq(targets)
                prior_age_correct_by_label[label] = prior_age_correct
                prior_age_total_correct[label] += int(prior_age_correct.sum().item())
        if prior_old_configs:
            prior_old_correct_by_label = {}
            old_bias = old_class_mask.view(1, -1)
            for label, prior_label, _old_label, gamma in prior_old_configs:
                biased_scores = (
                    prior_scores_by_label[prior_label].clamp_min(1e-08).log()
                    + gamma * old_bias
                )
                prior_old_correct = biased_scores.argmax(dim=1).eq(targets)
                prior_old_correct_by_label[label] = prior_old_correct
                prior_old_total_correct[label] += int(prior_old_correct.sum().item())
        temp_correct_by_label = {}
        for label, grid_prior in temp_grid.items():
            weight = temp_weights[label].view(1, -1, 1)
            temp_probs = torch.softmax(logits * weight, dim=-1)
            temp_scores = (temp_probs * grid_prior.t().unsqueeze(0)).sum(dim=1)
            temp_correct = temp_scores.argmax(dim=1).eq(targets)
            temp_correct_by_label[label] = temp_correct
            temp_total_correct[label] += int(temp_correct.sum().item())
        visual_bias_correct_by_label = {}
        visual_bias_scores_by_label = {}
        for label, biased_prior in visual_bias_priors.items():
            biased_scores = (probs * biased_prior.t().unsqueeze(0)).sum(dim=1)
            visual_bias_scores_by_label[label] = biased_scores
            biased_correct = biased_scores.argmax(dim=1).eq(targets)
            visual_bias_correct_by_label[label] = biased_correct
            visual_bias_total_correct[label] += int(biased_correct.sum().item())
        visual_age_bias_correct_by_label = {}
        for label, biased_prior in visual_age_bias_priors.items():
            biased_scores = (probs * biased_prior.t().unsqueeze(0)).sum(dim=1)
            biased_correct = biased_scores.argmax(dim=1).eq(targets)
            visual_age_bias_correct_by_label[label] = biased_correct
            visual_age_bias_total_correct[label] += int(biased_correct.sum().item())
        if visual_bias_age_configs:
            visual_bias_age_correct_by_label = {}
            age_bias = class_age.view(1, -1)
            for label, visual_label, _age_label, gamma in visual_bias_age_configs:
                biased_scores = (
                    visual_bias_scores_by_label[visual_label].clamp_min(1e-08).log()
                    + gamma * age_bias
                )
                biased_correct = biased_scores.argmax(dim=1).eq(targets)
                visual_bias_age_correct_by_label[label] = biased_correct
                visual_bias_age_total_correct[label] += int(biased_correct.sum().item())
        if visual_bias_age_cap_configs:
            visual_bias_age_cap_correct_by_label = {}
            for (
                label,
                visual_label,
                _age_label,
                gamma,
                cap,
            ) in visual_bias_age_cap_configs:
                capped_age_bias = class_age.clamp_max(float(cap)).view(1, -1)
                biased_scores = (
                    visual_bias_scores_by_label[visual_label].clamp_min(1e-08).log()
                    + float(gamma) * capped_age_bias
                )
                biased_correct = biased_scores.argmax(dim=1).eq(targets)
                visual_bias_age_cap_correct_by_label[label] = biased_correct
                visual_bias_age_cap_total_correct[label] += int(
                    biased_correct.sum().item()
                )
        if visual_bias_old_configs:
            visual_bias_old_correct_by_label = {}
            old_bias = old_class_mask.view(1, -1)
            for label, visual_label, _old_label, gamma in visual_bias_old_configs:
                biased_scores = (
                    visual_bias_scores_by_label[visual_label].clamp_min(1e-08).log()
                    + gamma * old_bias
                )
                biased_correct = biased_scores.argmax(dim=1).eq(targets)
                visual_bias_old_correct_by_label[label] = biased_correct
                visual_bias_old_total_correct[label] += int(biased_correct.sum().item())
        age_bias_correct_by_label = {}
        if age_bias_configs:
            log_scores_for_bias = scores.clamp_min(1e-08).log()
            age_bias = class_age.view(1, -1)
            for label, gamma in age_bias_configs:
                biased_scores = log_scores_for_bias + float(gamma) * age_bias
                biased_correct = biased_scores.argmax(dim=1).eq(targets)
                age_bias_correct_by_label[label] = biased_correct
                age_bias_total_correct[label] += int(biased_correct.sum().item())
        old_bias_correct_by_label = {}
        if old_bias_configs:
            log_scores_for_bias = scores.clamp_min(1e-08).log()
            old_bias = old_class_mask.view(1, -1)
            for label, gamma in old_bias_configs:
                biased_scores = log_scores_for_bias + float(gamma) * old_bias
                biased_correct = biased_scores.argmax(dim=1).eq(targets)
                old_bias_correct_by_label[label] = biased_correct
                old_bias_total_correct[label] += int(biased_correct.sum().item())
        if age_mix_configs or class_mix_configs:
            bridge_prob = scores / scores.sum(dim=1, keepdim=True).clamp_min(1e-08)
            text_prob = torch.softmax(scale * image.matmul(text.float().t()), dim=-1)
            log_bridge = bridge_prob.clamp_min(1e-08).log()
            log_text = text_prob.clamp_min(1e-08).log()
        if age_mix_configs:
            mix_correct_by_label = {}
            for label, *_ in age_mix_configs:
                beta = age_mix_beta[label].unsqueeze(0)
                mix_scores = (1.0 - beta) * log_text + beta * log_bridge
                mix_correct = mix_scores.argmax(dim=1).eq(targets)
                mix_correct_by_label[label] = mix_correct
                mix_total_correct[label] += int(mix_correct.sum().item())
        if class_mix_configs:
            class_mix_correct_by_label = {}
            class_mix_scores_by_label = {}
            for label, *_ in class_mix_configs:
                beta = class_mix_beta[label].unsqueeze(0)
                mix_scores = (1.0 - beta) * log_text + beta * log_bridge
                class_mix_scores_by_label[label] = mix_scores
                mix_correct = mix_scores.argmax(dim=1).eq(targets)
                class_mix_correct_by_label[label] = mix_correct
                class_mix_total_correct[label] += int(mix_correct.sum().item())
        if prior_class_mix_configs:
            prior_class_mix_correct_by_label = {}
            for label, prior_label, _mix_label in prior_class_mix_configs:
                beta = prior_class_mix_beta[label].unsqueeze(0)
                grid_scores = prior_scores_by_label[prior_label]
                grid_bridge_prob = grid_scores / grid_scores.sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-08)
                log_grid_bridge = grid_bridge_prob.clamp_min(1e-08).log()
                mix_scores = (1.0 - beta) * log_text + beta * log_grid_bridge
                mix_correct = mix_scores.argmax(dim=1).eq(targets)
                prior_class_mix_correct_by_label[label] = mix_correct
                prior_class_mix_total_correct[label] += int(mix_correct.sum().item())
        if subset_prior_class_mix_configs:
            subset_prior_class_mix_correct_by_label = {}
            for (
                label,
                kh_label,
                prior_label,
                _mix_label,
            ) in subset_prior_class_mix_configs:
                beta = subset_prior_class_mix_beta[label].unsqueeze(0)
                subset_label = "{0}__{1}".format(kh_label, prior_label)
                sub_scores = subset_prior_scores_by_label[subset_label]
                sub_bridge_prob = sub_scores / sub_scores.sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-08)
                log_sub_bridge = sub_bridge_prob.clamp_min(1e-08).log()
                mix_scores = (1.0 - beta) * log_text + beta * log_sub_bridge
                mix_correct = mix_scores.argmax(dim=1).eq(targets)
                subset_prior_class_mix_correct_by_label[label] = mix_correct
                subset_prior_class_mix_total_correct[label] += int(
                    mix_correct.sum().item()
                )
        if class_mix_age_configs:
            class_mix_age_correct_by_label = {}
            age_bias = class_age.view(1, -1)
            for label, mix_label, _age_label, gamma in class_mix_age_configs:
                mix_scores = class_mix_scores_by_label[mix_label] + gamma * age_bias
                mix_age_correct = mix_scores.argmax(dim=1).eq(targets)
                class_mix_age_correct_by_label[label] = mix_age_correct
                class_mix_age_total_correct[label] += int(mix_age_correct.sum().item())
        if class_mix_old_configs:
            class_mix_old_correct_by_label = {}
            old_bias = old_class_mask.view(1, -1)
            for label, mix_label, _old_label, gamma in class_mix_old_configs:
                mix_scores = class_mix_scores_by_label[mix_label] + gamma * old_bias
                mix_old_correct = mix_scores.argmax(dim=1).eq(targets)
                class_mix_old_correct_by_label[label] = mix_old_correct
                class_mix_old_total_correct[label] += int(mix_old_correct.sum().item())
        if class_mix_age_old_configs:
            class_mix_age_old_correct_by_label = {}
            age_bias = class_age.view(1, -1)
            old_bias = old_class_mask.view(1, -1)
            for (
                label,
                mix_label,
                _age_label,
                age_gamma,
                _old_label,
                old_gamma,
            ) in class_mix_age_old_configs:
                mix_scores = (
                    class_mix_scores_by_label[mix_label]
                    + age_gamma * age_bias
                    + old_gamma * old_bias
                )
                mix_age_old_correct = mix_scores.argmax(dim=1).eq(targets)
                class_mix_age_old_correct_by_label[label] = mix_age_old_correct
                class_mix_age_old_total_correct[label] += int(
                    mix_age_old_correct.sum().item()
                )
        total_correct += int(correct.sum().item())
        total_seen += int(targets.numel())
        for tid in sorted(set((int(x) for x in task_ids.detach().cpu().tolist()))):
            mask = task_ids == tid
            correct_by_task[tid] = correct_by_task.get(tid, 0) + int(
                correct[mask].sum().item()
            )
            total_by_task[tid] = total_by_task.get(tid, 0) + int(mask.sum().item())
            for label, *_ in age_mix_configs:
                mix_correct = mix_correct_by_label[label]
                mix_correct_by_task[label][tid] = mix_correct_by_task[label].get(
                    tid, 0
                ) + int(mix_correct[mask].sum().item())
                mix_total_by_task[label][tid] = mix_total_by_task[label].get(
                    tid, 0
                ) + int(mask.sum().item())
            for label, *_ in class_mix_configs:
                class_mix_correct = class_mix_correct_by_label[label]
                class_mix_correct_by_task[label][tid] = class_mix_correct_by_task[
                    label
                ].get(tid, 0) + int(class_mix_correct[mask].sum().item())
                class_mix_total_by_task[label][tid] = class_mix_total_by_task[
                    label
                ].get(tid, 0) + int(mask.sum().item())
            for label, _prior_label, _mix_label in prior_class_mix_configs:
                prior_class_mix_correct = prior_class_mix_correct_by_label[label]
                prior_class_mix_correct_by_task[label][tid] = (
                    prior_class_mix_correct_by_task[label].get(tid, 0)
                    + int(prior_class_mix_correct[mask].sum().item())
                )
                prior_class_mix_total_by_task[label][tid] = (
                    prior_class_mix_total_by_task[label].get(tid, 0)
                    + int(mask.sum().item())
                )
            for (
                label,
                _kh_label,
                _prior_label,
                _mix_label,
            ) in subset_prior_class_mix_configs:
                subset_mix_correct = subset_prior_class_mix_correct_by_label[label]
                subset_prior_class_mix_correct_by_task[label][tid] = (
                    subset_prior_class_mix_correct_by_task[label].get(tid, 0)
                    + int(subset_mix_correct[mask].sum().item())
                )
                subset_prior_class_mix_total_by_task[label][tid] = (
                    subset_prior_class_mix_total_by_task[label].get(tid, 0)
                    + int(mask.sum().item())
                )
            for label, _mix_label, _age_label, _gamma in class_mix_age_configs:
                class_mix_age_correct = class_mix_age_correct_by_label[label]
                class_mix_age_correct_by_task[label][tid] = (
                    class_mix_age_correct_by_task[label].get(tid, 0)
                    + int(class_mix_age_correct[mask].sum().item())
                )
                class_mix_age_total_by_task[label][tid] = class_mix_age_total_by_task[
                    label
                ].get(tid, 0) + int(mask.sum().item())
            for label, _mix_label, _old_label, _gamma in class_mix_old_configs:
                class_mix_old_correct = class_mix_old_correct_by_label[label]
                class_mix_old_correct_by_task[label][tid] = (
                    class_mix_old_correct_by_task[label].get(tid, 0)
                    + int(class_mix_old_correct[mask].sum().item())
                )
                class_mix_old_total_by_task[label][tid] = class_mix_old_total_by_task[
                    label
                ].get(tid, 0) + int(mask.sum().item())
            for (
                label,
                _mix_label,
                _age_label,
                _age_gamma,
                _old_label,
                _old_gamma,
            ) in class_mix_age_old_configs:
                class_mix_age_old_correct = class_mix_age_old_correct_by_label[label]
                class_mix_age_old_correct_by_task[label][tid] = (
                    class_mix_age_old_correct_by_task[label].get(tid, 0)
                    + int(class_mix_age_old_correct[mask].sum().item())
                )
                class_mix_age_old_total_by_task[label][tid] = (
                    class_mix_age_old_total_by_task[label].get(tid, 0)
                    + int(mask.sum().item())
                )
            for label in prior_grid:
                grid_correct = prior_correct_by_label[label]
                prior_correct_by_task[label][tid] = prior_correct_by_task[label].get(
                    tid, 0
                ) + int(grid_correct[mask].sum().item())
                prior_total_by_task[label][tid] = prior_total_by_task[label].get(
                    tid, 0
                ) + int(mask.sum().item())
            for label, _kh_label, _prior_label in subset_prior_configs:
                sub_correct = subset_prior_correct_by_label[label]
                subset_prior_correct_by_task[label][tid] = subset_prior_correct_by_task[
                    label
                ].get(tid, 0) + int(sub_correct[mask].sum().item())
                subset_prior_total_by_task[label][tid] = subset_prior_total_by_task[
                    label
                ].get(tid, 0) + int(mask.sum().item())
            for label, _prior_label, _age_label, _gamma in prior_age_configs:
                prior_age_correct = prior_age_correct_by_label[label]
                prior_age_correct_by_task[label][tid] = prior_age_correct_by_task[
                    label
                ].get(tid, 0) + int(prior_age_correct[mask].sum().item())
                prior_age_total_by_task[label][tid] = prior_age_total_by_task[
                    label
                ].get(tid, 0) + int(mask.sum().item())
            for label, _prior_label, _old_label, _gamma in prior_old_configs:
                prior_old_correct = prior_old_correct_by_label[label]
                prior_old_correct_by_task[label][tid] = prior_old_correct_by_task[
                    label
                ].get(tid, 0) + int(prior_old_correct[mask].sum().item())
                prior_old_total_by_task[label][tid] = prior_old_total_by_task[
                    label
                ].get(tid, 0) + int(mask.sum().item())
            for label in temp_grid:
                temp_correct = temp_correct_by_label[label]
                temp_correct_by_task[label][tid] = temp_correct_by_task[label].get(
                    tid, 0
                ) + int(temp_correct[mask].sum().item())
                temp_total_by_task[label][tid] = temp_total_by_task[label].get(
                    tid, 0
                ) + int(mask.sum().item())
            for label, _ in visual_bias_configs:
                biased_correct = visual_bias_correct_by_label[label]
                visual_bias_correct_by_task[label][tid] = visual_bias_correct_by_task[
                    label
                ].get(tid, 0) + int(biased_correct[mask].sum().item())
                visual_bias_total_by_task[label][tid] = visual_bias_total_by_task[
                    label
                ].get(tid, 0) + int(mask.sum().item())
            for label, _base, _slope in visual_age_bias_configs:
                biased_correct = visual_age_bias_correct_by_label[label]
                visual_age_bias_correct_by_task[label][tid] = (
                    visual_age_bias_correct_by_task[label].get(tid, 0)
                    + int(biased_correct[mask].sum().item())
                )
                visual_age_bias_total_by_task[label][tid] = (
                    visual_age_bias_total_by_task[label].get(tid, 0)
                    + int(mask.sum().item())
                )
            for label, _visual_label, _age_label, _gamma in visual_bias_age_configs:
                biased_correct = visual_bias_age_correct_by_label[label]
                visual_bias_age_correct_by_task[label][tid] = (
                    visual_bias_age_correct_by_task[label].get(tid, 0)
                    + int(biased_correct[mask].sum().item())
                )
                visual_bias_age_total_by_task[label][tid] = (
                    visual_bias_age_total_by_task[label].get(tid, 0)
                    + int(mask.sum().item())
                )
            for (
                label,
                _visual_label,
                _age_label,
                _gamma,
                _cap,
            ) in visual_bias_age_cap_configs:
                biased_correct = visual_bias_age_cap_correct_by_label[label]
                visual_bias_age_cap_correct_by_task[label][tid] = (
                    visual_bias_age_cap_correct_by_task[label].get(tid, 0)
                    + int(biased_correct[mask].sum().item())
                )
                visual_bias_age_cap_total_by_task[label][tid] = (
                    visual_bias_age_cap_total_by_task[label].get(tid, 0)
                    + int(mask.sum().item())
                )
            for label, _visual_label, _old_label, _gamma in visual_bias_old_configs:
                biased_correct = visual_bias_old_correct_by_label[label]
                visual_bias_old_correct_by_task[label][tid] = (
                    visual_bias_old_correct_by_task[label].get(tid, 0)
                    + int(biased_correct[mask].sum().item())
                )
                visual_bias_old_total_by_task[label][tid] = (
                    visual_bias_old_total_by_task[label].get(tid, 0)
                    + int(mask.sum().item())
                )
            for label, _ in age_bias_configs:
                biased_correct = age_bias_correct_by_label[label]
                age_bias_correct_by_task[label][tid] = age_bias_correct_by_task[
                    label
                ].get(tid, 0) + int(biased_correct[mask].sum().item())
                age_bias_total_by_task[label][tid] = age_bias_total_by_task[label].get(
                    tid, 0
                ) + int(mask.sum().item())
            for label, _ in old_bias_configs:
                biased_correct = old_bias_correct_by_label[label]
                old_bias_correct_by_task[label][tid] = old_bias_correct_by_task[
                    label
                ].get(tid, 0) + int(biased_correct[mask].sum().item())
                old_bias_total_by_task[label][tid] = old_bias_total_by_task[label].get(
                    tid, 0
                ) + int(mask.sum().item())
    acc_per_task = [
        100.0 * correct_by_task.get(tid, 0) / max(1, total_by_task.get(tid, 0))
        for tid in range(task_id + 1)
    ]
    result = {
        "task": int(task_id),
        "num_classes_eval": int(num_classes_eval),
        "num_samples": int(total_seen),
        "acc": 100.0 * total_correct / max(1, total_seen),
        "avg_acc_per_task": float(np.mean(acc_per_task)) if acc_per_task else 0.0,
        "acc_per_task": acc_per_task,
    }
    if age_mix_configs:
        age_mix = {}
        for label, beta_min, beta_max, tau in age_mix_configs:
            mix_acc_per_task = [
                100.0
                * mix_correct_by_task[label].get(tid, 0)
                / max(1, mix_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            age_mix[label] = {
                "beta_min": float(beta_min),
                "beta_max": float(beta_max),
                "tau": float(tau),
                "acc": 100.0 * mix_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(mix_acc_per_task)) if mix_acc_per_task else 0.0
                ),
                "acc_per_task": mix_acc_per_task,
            }
        result["age_mix"] = age_mix
    if class_mix_configs:
        class_mix = {}
        for label, *_ in class_mix_configs:
            class_mix_acc_per_task = [
                100.0
                * class_mix_correct_by_task[label].get(tid, 0)
                / max(1, class_mix_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            class_mix[label] = {
                **class_mix_diag.get(label, {}),
                "acc": 100.0 * class_mix_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(class_mix_acc_per_task))
                    if class_mix_acc_per_task
                    else 0.0
                ),
                "acc_per_task": class_mix_acc_per_task,
            }
        result["class_mix"] = class_mix
    if prior_class_mix_configs:
        prior_class_mix = {}
        for label, prior_label, mix_label in prior_class_mix_configs:
            mix_acc_per_task = [
                100.0
                * prior_class_mix_correct_by_task[label].get(tid, 0)
                / max(1, prior_class_mix_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            prior_class_mix[label] = {
                **prior_class_mix_diag.get(label, {}),
                "prior_label": prior_label,
                "mix_label": mix_label,
                "acc": 100.0
                * prior_class_mix_total_correct[label]
                / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(mix_acc_per_task)) if mix_acc_per_task else 0.0
                ),
                "acc_per_task": mix_acc_per_task,
            }
        result["prior_class_mix"] = prior_class_mix
    if subset_prior_class_mix_configs:
        subset_prior_class_mix = {}
        for label, kh_label, prior_label, mix_label in subset_prior_class_mix_configs:
            mix_acc_per_task = [
                100.0
                * subset_prior_class_mix_correct_by_task[label].get(tid, 0)
                / max(1, subset_prior_class_mix_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            subset_prior_class_mix[label] = {
                **subset_prior_class_mix_diag.get(label, {}),
                "kh_label": kh_label,
                "prior_label": prior_label,
                "mix_label": mix_label,
                "acc": 100.0
                * subset_prior_class_mix_total_correct[label]
                / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(mix_acc_per_task)) if mix_acc_per_task else 0.0
                ),
                "acc_per_task": mix_acc_per_task,
            }
        result["subset_prior_class_mix"] = subset_prior_class_mix
    if class_mix_age_configs:
        class_mix_age = {}
        for label, mix_label, age_label, gamma in class_mix_age_configs:
            class_mix_age_acc_per_task = [
                100.0
                * class_mix_age_correct_by_task[label].get(tid, 0)
                / max(1, class_mix_age_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            class_mix_age[label] = {
                **class_mix_diag.get(mix_label, {}),
                "mix_label": mix_label,
                "age_label": age_label,
                "gamma": float(gamma),
                "acc": 100.0 * class_mix_age_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(class_mix_age_acc_per_task))
                    if class_mix_age_acc_per_task
                    else 0.0
                ),
                "acc_per_task": class_mix_age_acc_per_task,
            }
        result["class_mix_age_bias"] = class_mix_age
    if class_mix_old_configs:
        class_mix_old = {}
        for label, mix_label, old_label, gamma in class_mix_old_configs:
            class_mix_old_acc_per_task = [
                100.0
                * class_mix_old_correct_by_task[label].get(tid, 0)
                / max(1, class_mix_old_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            class_mix_old[label] = {
                **class_mix_diag.get(mix_label, {}),
                "mix_label": mix_label,
                "old_label": old_label,
                "gamma": float(gamma),
                "acc": 100.0 * class_mix_old_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(class_mix_old_acc_per_task))
                    if class_mix_old_acc_per_task
                    else 0.0
                ),
                "acc_per_task": class_mix_old_acc_per_task,
            }
        result["class_mix_old_bias"] = class_mix_old
    if class_mix_age_old_configs:
        class_mix_age_old = {}
        for (
            label,
            mix_label,
            age_label,
            age_gamma,
            old_label,
            old_gamma,
        ) in class_mix_age_old_configs:
            class_mix_age_old_acc_per_task = [
                100.0
                * class_mix_age_old_correct_by_task[label].get(tid, 0)
                / max(1, class_mix_age_old_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            class_mix_age_old[label] = {
                **class_mix_diag.get(mix_label, {}),
                "mix_label": mix_label,
                "age_label": age_label,
                "age_gamma": float(age_gamma),
                "old_label": old_label,
                "old_gamma": float(old_gamma),
                "acc": 100.0
                * class_mix_age_old_total_correct[label]
                / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(class_mix_age_old_acc_per_task))
                    if class_mix_age_old_acc_per_task
                    else 0.0
                ),
                "acc_per_task": class_mix_age_old_acc_per_task,
            }
        result["class_mix_age_old_bias"] = class_mix_age_old
    if prior_grid:
        prior_grid_result = {}
        for label, bank in prior_grid.items():
            grid_acc_per_task = [
                100.0
                * prior_correct_by_task[label].get(tid, 0)
                / max(1, prior_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            prior_grid_result[label] = {
                "acc": 100.0 * prior_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(grid_acc_per_task)) if grid_acc_per_task else 0.0
                ),
                "acc_per_task": grid_acc_per_task,
            }
        result["prior_grid"] = prior_grid_result
    if subset_prior_configs:
        subset_prior_grid_result = {}
        for label, kh_label, prior_label in subset_prior_configs:
            grid_acc_per_task = [
                100.0
                * subset_prior_correct_by_task[label].get(tid, 0)
                / max(1, subset_prior_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            subset_prior_grid_result[label] = {
                "kh_label": kh_label,
                "prior_label": prior_label,
                "acc": 100.0 * subset_prior_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(grid_acc_per_task)) if grid_acc_per_task else 0.0
                ),
                "acc_per_task": grid_acc_per_task,
            }
        result["subset_prior_grid"] = subset_prior_grid_result
    if prior_age_configs:
        prior_age_result = {}
        for label, prior_label, age_label, gamma in prior_age_configs:
            prior_age_acc_per_task = [
                100.0
                * prior_age_correct_by_task[label].get(tid, 0)
                / max(1, prior_age_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            prior_age_result[label] = {
                "prior_label": prior_label,
                "age_label": age_label,
                "gamma": float(gamma),
                "acc": 100.0 * prior_age_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(prior_age_acc_per_task))
                    if prior_age_acc_per_task
                    else 0.0
                ),
                "acc_per_task": prior_age_acc_per_task,
            }
        result["prior_age_bias"] = prior_age_result
    if prior_old_configs:
        prior_old_result = {}
        for label, prior_label, old_label, gamma in prior_old_configs:
            prior_old_acc_per_task = [
                100.0
                * prior_old_correct_by_task[label].get(tid, 0)
                / max(1, prior_old_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            prior_old_result[label] = {
                "prior_label": prior_label,
                "old_label": old_label,
                "gamma": float(gamma),
                "acc": 100.0 * prior_old_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(prior_old_acc_per_task))
                    if prior_old_acc_per_task
                    else 0.0
                ),
                "acc_per_task": prior_old_acc_per_task,
            }
        result["prior_old_bias"] = prior_old_result
    if temp_grid:
        temp_grid_result = {}
        for label, bank in temp_grid.items():
            temp_acc_per_task = [
                100.0
                * temp_correct_by_task[label].get(tid, 0)
                / max(1, temp_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            temp_grid_result[label] = {
                "acc": 100.0 * temp_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(temp_acc_per_task)) if temp_acc_per_task else 0.0
                ),
                "acc_per_task": temp_acc_per_task,
            }
        result["temp_grid"] = temp_grid_result
    if visual_bias_configs:
        visual_bias_result = {}
        for label, bias in visual_bias_configs:
            biased_acc_per_task = [
                100.0
                * visual_bias_correct_by_task[label].get(tid, 0)
                / max(1, visual_bias_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            visual_bias_result[label] = {
                "bias": float(bias),
                "acc": 100.0 * visual_bias_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(biased_acc_per_task)) if biased_acc_per_task else 0.0
                ),
                "acc_per_task": biased_acc_per_task,
            }
        result["visual_bias"] = visual_bias_result
    if visual_age_bias_configs:
        visual_age_bias_result = {}
        for label, base, slope in visual_age_bias_configs:
            biased_acc_per_task = [
                100.0
                * visual_age_bias_correct_by_task[label].get(tid, 0)
                / max(1, visual_age_bias_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            visual_age_bias_result[label] = {
                "base": float(base),
                "slope": float(slope),
                "acc": 100.0
                * visual_age_bias_total_correct[label]
                / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(biased_acc_per_task)) if biased_acc_per_task else 0.0
                ),
                "acc_per_task": biased_acc_per_task,
            }
        result["visual_age_bias"] = visual_age_bias_result
    if visual_bias_age_configs:
        visual_bias_age_result = {}
        for label, visual_label, age_label, gamma in visual_bias_age_configs:
            biased_acc_per_task = [
                100.0
                * visual_bias_age_correct_by_task[label].get(tid, 0)
                / max(1, visual_bias_age_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            visual_bias_age_result[label] = {
                "visual_label": visual_label,
                "age_label": age_label,
                "gamma": float(gamma),
                "acc": 100.0
                * visual_bias_age_total_correct[label]
                / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(biased_acc_per_task)) if biased_acc_per_task else 0.0
                ),
                "acc_per_task": biased_acc_per_task,
            }
        result["visual_bias_age_bias"] = visual_bias_age_result
    if visual_bias_age_cap_configs:
        visual_bias_age_cap_result = {}
        for label, visual_label, age_label, gamma, cap in visual_bias_age_cap_configs:
            biased_acc_per_task = [
                100.0
                * visual_bias_age_cap_correct_by_task[label].get(tid, 0)
                / max(1, visual_bias_age_cap_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            visual_bias_age_cap_result[label] = {
                "visual_label": visual_label,
                "age_label": age_label,
                "gamma": float(gamma),
                "cap": float(cap),
                "acc": 100.0
                * visual_bias_age_cap_total_correct[label]
                / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(biased_acc_per_task)) if biased_acc_per_task else 0.0
                ),
                "acc_per_task": biased_acc_per_task,
            }
        result["visual_bias_age_cap_bias"] = visual_bias_age_cap_result
    if visual_bias_old_configs:
        visual_bias_old_result = {}
        for label, visual_label, old_label, gamma in visual_bias_old_configs:
            biased_acc_per_task = [
                100.0
                * visual_bias_old_correct_by_task[label].get(tid, 0)
                / max(1, visual_bias_old_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            visual_bias_old_result[label] = {
                "visual_label": visual_label,
                "old_label": old_label,
                "gamma": float(gamma),
                "acc": 100.0
                * visual_bias_old_total_correct[label]
                / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(biased_acc_per_task)) if biased_acc_per_task else 0.0
                ),
                "acc_per_task": biased_acc_per_task,
            }
        result["visual_bias_old_bias"] = visual_bias_old_result
    if age_bias_configs:
        age_bias_result = {}
        for label, gamma in age_bias_configs:
            biased_acc_per_task = [
                100.0
                * age_bias_correct_by_task[label].get(tid, 0)
                / max(1, age_bias_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            age_bias_result[label] = {
                "gamma": float(gamma),
                "acc": 100.0 * age_bias_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(biased_acc_per_task)) if biased_acc_per_task else 0.0
                ),
                "acc_per_task": biased_acc_per_task,
            }
        result["age_bias"] = age_bias_result
    if old_bias_configs:
        old_bias_result = {}
        for label, gamma in old_bias_configs:
            biased_acc_per_task = [
                100.0
                * old_bias_correct_by_task[label].get(tid, 0)
                / max(1, old_bias_total_by_task[label].get(tid, 0))
                for tid in range(task_id + 1)
            ]
            old_bias_result[label] = {
                "gamma": float(gamma),
                "acc": 100.0 * old_bias_total_correct[label] / max(1, total_seen),
                "avg_acc_per_task": (
                    float(np.mean(biased_acc_per_task)) if biased_acc_per_task else 0.0
                ),
                "acc_per_task": biased_acc_per_task,
            }
        result["old_bias"] = old_bias_result
    return result


def _train_one_epoch(
    *,
    model,
    teacher,
    loader: DataLoader,
    tokens_cur: torch.Tensor,
    prompt_cur: torch.Tensor | None,
    prompt_cur_base: torch.Tensor | None,
    prompt_cur_init_feat: torch.Tensor | None,
    prompt_residual_scale: float,
    text_old_ref: torch.Tensor | None,
    text_cur_ref: torch.Tensor | None,
    text_seen_ref: torch.Tensor | None,
    visual_rank_proto_ref: torch.Tensor | None,
    kd_topm_indices: torch.Tensor | None,
    device: torch.device,
    block_start: int,
    optimizer: torch.optim.Optimizer,
    kd_weight: float,
    tau: float,
    kd_norm: str = "none",
    kd_loss_type: str = "kl",
    kd_rank_tau: float = 1.0,
    kd_rank_margin: float = 0.0,
    kd_rank_weight: float = 1.0,
    kd_bi_kl: bool = False,
    kd_class_weight: float = 1.0,
    kd_class_tau: float = -1.0,
    kd_intra_tau: float = -1.0,
    kd_intra_weight: float = 0.0,
    kd_intra_scope: str = "topm_union",
    kd_conf_topq: float = 1.0,
    kd_conf_margin: float = 0.0,
    kd_conf_entropy_max: float = 1.0,
    g_grad_surgery: str = "none",
    g_grad_surgery_eps: float = 1e-12,
    visual_rank_weight: float = 0.0,
    visual_rank_scale: float = 10.0,
    visual_rank_tau: float = 1.0,
    visual_rank_margin: float = 0.0,
    i_semantic_weight: float = 0.0,
    i_semantic_tau: float = 5.0,
    i_semantic_norm: str = "zscore",
    bridge_pseudo_text_bank: torch.Tensor | None = None,
    bridge_pseudo_weight: float = 0.0,
    bridge_pseudo_loss: str = "classmask",
    btc_tokens_seen: torch.Tensor | None = None,
    btc_visual_proto_seen: torch.Tensor | None = None,
    btc_proto_valid_seen: torch.Tensor | None = None,
    btc_alphas: torch.Tensor | None = None,
    btc_weight: float = 0.0,
    btc_teacher_scale: float = 10.0,
    btc_student_scale: float = 10.0,
    btc_mix_tau: float = 2.0,
    btc_kl_tau: float = 1.0,
    btc_ema_momentum: float = 0.99,
    btc_target_offset: int = 0,
    btc_target: str = "text",
    ce_branch: str = "full",
    bridge_route_enabled: bool = False,
    bridge_alphas: torch.Tensor | None = None,
    bridge_visual_proto_cur: torch.Tensor | None = None,
    bridge_class_route_cur: torch.Tensor | None = None,
    bridge_route_gamma: float = 1.0,
    bridge_class_eta: float = 0.5,
    bridge_ce_rho: float = 0.5,
    bridge_kd_kappa: float = 1.0,
    agreement_visual_proto_seen: torch.Tensor | None = None,
    agreement_text_seen: torch.Tensor | None = None,
    agreement_scale: float = 10.0,
    agreement_beta: float = 0.1,
    agreement_ce_floor: float = 0.25,
    agreement_kd_gamma: float = 1.0,
    agreement_kd_mode: str = "boost",
    agreement_kd_global: float = 0.0,
    agreement_kd_topq: float = 0.3,
    agreement_ce_mode: str = "full",
    tokens_seen_sep: torch.Tensor | None = None,
    block_end: int | None = None,
    i_sep_weight: float = 0.0,
    class_i_rank: int = 0,
    class_i_sep_weight: float = 0.0,
    class_i_last_n: int = 0,
    total_visual_blocks: int = 12,
    frozen_g_rank: int = 0,
) -> dict:
    model.train()
    if teacher is not None:
        teacher.eval()
    (
        total_ce,
        total_kd,
        total_kd_intra,
        total_vrank,
        total_i_sem,
        total_pseudo,
        total_btc,
        total_sep,
        total_loss,
        total_seen,
    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    total_route, total_alpha, total_bridge_v, total_bridge_t = (0.0, 0.0, 0.0, 0.0)
    total_agree_jsd, total_agree_ce_w, total_agree_kd_w = (0.0, 0.0, 0.0)
    total_agree_ce_std, total_agree_kd_std = (0.0, 0.0)
    total_kd_conf_keep, total_kd_conf_gap, total_kd_conf_entropy = (0.0, 0.0, 0.0)
    total_gs_cos, total_gs_conflict, total_gs_ce_norm, total_gs_protect_norm = (
        0.0,
        0.0,
        0.0,
        0.0,
    )
    scale = model.model.logit_scale.exp()
    teacher_scale = teacher.model.logit_scale.exp() if teacher is not None else None
    for inputs, targets, *_rest in loader:
        inputs = inputs.to(device)
        targets = targets.to(device).long()
        sample_indices = None
        y = targets - int(block_start)
        optimizer.zero_grad(set_to_none=True)
        _set_loda_branch(model, ce_branch)
        split_ce_active = (
            None is not None and None is not None and (str("full") == "split_gi")
        )
        image = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
        text_cur = _encode_text_tokens_train(model, tokens_cur, None, None, None, 1.0)
        logits_cur = scale * image.matmul(text_cur.t())
        loss_ce_vec = F.cross_entropy(logits_cur, y, reduction="none")
        route = torch.zeros_like(loss_ce_vec)
        route_diag = None
        agreement_ce_weight = None
        agreement_kd_weight = None
        agreement_jsd = None
        ce_weight = (1.0 - float(0.5) * route).clamp_min(0.0)
        loss_ce = (ce_weight * loss_ce_vec).mean()
        ce_backward_done = False
        loss_kd = inputs.new_tensor(0.0)
        loss_kd_intra = inputs.new_tensor(0.0)
        loss_vrank = inputs.new_tensor(0.0)
        teacher_image_for_rank = None
        student_g_for_rank = None
        kd_mode = str("kl")
        kd_class_tau_eff = (
            float(kd_class_tau) if float(kd_class_tau) > 0 else float(tau)
        )
        kd_intra_tau_eff = (
            float(kd_intra_tau) if float(kd_intra_tau) > 0 else float(tau)
        )
        old_text_kd_active = (
            "kl" in ("kl", "rank", "kl_rank")
            and text_old_ref is not None
            and (text_old_ref.shape[0] > 0)
        )
        batch_matrix_kd_active = (
            "kl" == "batch_matrix" and None is not None and (None.shape[0] > 0)
        )
        kd_active = bool(False) or float(kd_weight) > 0
        if teacher is not None and (old_text_kd_active or False) and kd_active:
            with torch.no_grad():
                teacher_image = F.normalize(
                    teacher.model.encode_image(inputs).float(), dim=-1
                )
                teacher_image_for_rank = teacher_image
            _set_loda_branch(model, "g_only")
            student_g = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
            student_g_for_rank = student_g
            kd_sample_weight = 1.0 + float(1.0) * route
            kd_conf_keep = None
            kd_conf_gap = None
            kd_conf_entropy = None
            if old_text_kd_active:
                teacher_logits_full = teacher_scale * teacher_image.matmul(
                    text_old_ref.t()
                )
                student_logits_full = scale * student_g.matmul(text_old_ref.t())
                teacher_logits = teacher_logits_full
                student_logits = student_logits_full
                if kd_topm_indices is not None:
                    sample_topm = kd_topm_indices.to(device=device).index_select(
                        0, targets
                    )
                    teacher_logits = teacher_logits.gather(1, sample_topm)
                    student_logits = student_logits.gather(1, sample_topm)
                kd_conf_weight, kd_conf_keep, kd_conf_gap, kd_conf_entropy = (
                    _kd_confidence_weight(
                        teacher_logits,
                        topq=float(kd_conf_topq),
                        margin=float(kd_conf_margin),
                        entropy_max=float(kd_conf_entropy_max),
                    )
                )
                kd_sample_weight = kd_sample_weight * kd_conf_weight.to(
                    device=device, dtype=kd_sample_weight.dtype
                )
                teacher_logits_kl = _normalize_kd_logits(teacher_logits, str("none"))
                student_logits_kl = _normalize_kd_logits(student_logits, str("none"))
                kd_vec = _kd_loss_per_sample(
                    student_logits_kl, teacher_logits_kl, kd_class_tau_eff
                )
                loss_kd = (kd_sample_weight * kd_vec).mean()
                if bool(False) or float(kd_intra_weight) > 0:
                    if (
                        kd_topm_indices is not None
                        and str(kd_intra_scope) == "topm_union"
                    ):
                        batch_topm = (
                            kd_topm_indices.to(device=device)
                            .index_select(0, targets)
                            .reshape(-1)
                            .unique(sorted=True)
                        )
                        teacher_intra = teacher_logits_full.index_select(1, batch_topm)
                        student_intra = student_logits_full.index_select(1, batch_topm)
                    else:
                        teacher_intra = teacher_logits_full
                        student_intra = student_logits_full
                    if kd_conf_keep is not None and int(kd_conf_keep.sum().item()) >= 2:
                        keep_idx = kd_conf_keep.nonzero(as_tuple=False).flatten()
                        teacher_intra = teacher_intra.index_select(0, keep_idx)
                        student_intra = student_intra.index_select(0, keep_idx)
                    teacher_intra = _normalize_kd_logits(teacher_intra, str("none"))
                    student_intra = _normalize_kd_logits(student_intra, str("none"))
                    loss_kd_intra = _kd_loss_batch_intra(
                        student_intra, teacher_intra, kd_intra_tau_eff
                    )
                if kd_conf_keep is not None:
                    total_kd_conf_keep += float(
                        kd_conf_keep.detach().float().mean().item()
                    ) * int(inputs.shape[0])
                    total_kd_conf_gap += float(
                        kd_conf_gap.detach().mean().item()
                    ) * int(inputs.shape[0])
                    total_kd_conf_entropy += float(
                        kd_conf_entropy.detach().mean().item()
                    ) * int(inputs.shape[0])
        loss_kd_main = float(kd_weight) * (
            float(kd_class_weight) * loss_kd + float(kd_intra_weight) * loss_kd_intra
        )
        loss_visual_rank_main = float(0.0) * loss_vrank
        loss_main = loss_ce + loss_kd_main + loss_visual_rank_main
        loss_main.backward()
        loss_pseudo = inputs.new_tensor(0.0)
        loss_btc = inputs.new_tensor(0.0)
        loss_i_sem = inputs.new_tensor(0.0)
        if (
            float(i_semantic_weight) > 0
            and text_seen_ref is not None
            and (text_seen_ref.shape[0] > 0)
        ):
            if int(targets.max().item()) >= int(text_seen_ref.shape[0]):
                raise RuntimeError(
                    "I semantic loss requires current labels to be included in the seen text reference."
                )
            with torch.no_grad():
                text_ref = F.normalize(text_seen_ref.float(), dim=-1)
                class_text = text_ref.index_select(0, targets)
                semantic_logits = scale.detach() * class_text.matmul(text_ref.t())
                semantic_logits = _normalize_kd_logits(
                    semantic_logits, str(i_semantic_norm)
                )
            _set_loda_branch(model, "i_only")
            image_i = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
            logits_i = scale * image_i.matmul(text_seen_ref.t())
            logits_i = _normalize_kd_logits(logits_i, str(i_semantic_norm))
            loss_i_sem = _kd_loss_per_sample(
                logits_i, semantic_logits, float(i_semantic_tau)
            ).mean()
            (float(i_semantic_weight) * loss_i_sem).backward()
            _set_loda_branch(model, ce_branch)
        loss_sep = inputs.new_tensor(0.0)
        sep_weight = float(0.0)
        loss = (
            loss_main.detach()
            + float(0.0) * loss_pseudo.detach()
            + float(0.0) * loss_btc.detach()
            + float(i_semantic_weight) * loss_i_sem.detach()
            + 0.0 * loss_sep.detach()
        )
        _mask_loda_frozen_g_grads(model, int(0))
        optimizer.step()
        bs = int(inputs.shape[0])
        total_seen += bs
        total_ce += float(loss_ce.detach().item()) * bs
        total_kd += float(loss_kd.detach().item()) * bs
        total_kd_intra += float(loss_kd_intra.detach().item()) * bs
        total_vrank += float(loss_vrank.detach().item()) * bs
        total_i_sem += float(loss_i_sem.detach().item()) * bs
        total_pseudo += float(loss_pseudo.detach().item()) * bs
        total_btc += float(loss_btc.detach().item()) * bs
        total_sep += float(loss_sep.detach().item()) * bs
        total_loss += float(loss.detach().item()) * bs
        total_route += float(route.detach().mean().item()) * bs
    _set_loda_branch(model, ce_branch)
    denom = max(1, total_seen)
    return {
        "loss": total_loss / denom,
        "ce": total_ce / denom,
        "kd": total_kd / denom,
        "kd_intra": total_kd_intra / denom,
        "vrank": total_vrank / denom,
        "i_sem": total_i_sem / denom,
        "pseudo": total_pseudo / denom,
        "btc": total_btc / denom,
        "sep": total_sep / denom,
        "route": total_route / denom,
        "agree_jsd": total_agree_jsd / denom,
        "agree_ce_w": total_agree_ce_w / denom,
        "agree_kd_w": total_agree_kd_w / denom,
        "agree_ce_std": total_agree_ce_std / denom,
        "agree_kd_std": total_agree_kd_std / denom,
        "kd_conf_keep": total_kd_conf_keep / denom,
        "kd_conf_gap": total_kd_conf_gap / denom,
        "kd_conf_entropy": total_kd_conf_entropy / denom,
        "gs_cos": total_gs_cos / denom,
        "gs_conflict": total_gs_conflict / denom,
        "gs_ce_norm": total_gs_ce_norm / denom,
        "gs_protect_norm": total_gs_protect_norm / denom,
        "bridge_alpha": total_alpha / denom,
        "bridge_loss_v": total_bridge_v / denom,
        "bridge_loss_t": total_bridge_t / denom,
    }


@torch.no_grad()
def _eval_text_only_cil(
    *,
    model,
    eval_dataset,
    tokens_all: torch.Tensor,
    eval_tokens_all: torch.Tensor | None,
    prompt_seen: torch.Tensor | None,
    prompt_seen_init_feat: torch.Tensor | None,
    prompt_residual_scale: float,
    class_order: Sequence[int],
    task_id: int,
    cfg,
    device: torch.device,
) -> dict:
    model.eval()
    _set_loda_branch(model, "full")
    num_classes_eval = _seen_class_count(cfg, task_id)
    loader = DataLoader(
        eval_dataset[: task_id + 1],
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
    )
    idx_seen = torch.as_tensor(
        class_order[:num_classes_eval], device=device, dtype=torch.long
    )
    tokens_seen = _select_class_tokens(tokens_all, idx_seen)
    eval_tokens_seen = (
        _select_class_tokens(eval_tokens_all, idx_seen)
        if eval_tokens_all is not None
        else tokens_seen
    )
    prompt_seen_base = None
    text = _encode_text_tokens_eval(model, eval_tokens_seen, None, None, None, 1.0)
    scale = model.model.logit_scale.exp()
    total_correct, total_seen = (0, 0)
    correct_by_task: dict[int, int] = {}
    total_by_task: dict[int, int] = {}
    for inputs, targets, task_ids in loader:
        inputs = inputs.to(device)
        targets = targets.to(device).long()
        task_ids = task_ids.to(device).long()
        image = F.normalize(model.model.encode_image(inputs).float(), dim=-1)
        preds = (scale * image.matmul(text.t())).argmax(dim=1)
        correct = preds.eq(targets)
        total_correct += int(correct.sum().item())
        total_seen += int(targets.numel())
        for tid in sorted(set((int(x) for x in task_ids.detach().cpu().tolist()))):
            mask = task_ids == tid
            correct_by_task[tid] = correct_by_task.get(tid, 0) + int(
                correct[mask].sum().item()
            )
            total_by_task[tid] = total_by_task.get(tid, 0) + int(mask.sum().item())
    acc_per_task = [
        100.0 * correct_by_task.get(tid, 0) / max(1, total_by_task.get(tid, 0))
        for tid in range(task_id + 1)
    ]
    return {
        "task": int(task_id),
        "num_classes_eval": int(num_classes_eval),
        "num_samples": int(total_seen),
        "acc": 100.0 * total_correct / max(1, total_seen),
        "avg_acc_per_task": float(np.mean(acc_per_task)) if acc_per_task else 0.0,
        "acc_per_task": acc_per_task,
    }


def _mean_report(report: dict) -> dict:
    if not report:
        return {}
    keys = sorted({k for v in report.values() for k in v.keys()})
    out = {}
    for k in keys:
        vals = []
        for v in report.values():
            if k not in v:
                continue
            val = v[k]
            if isinstance(val, (int, float, np.integer, np.floating)):
                vals.append(float(val))
        if vals:
            out[k] = float(np.mean(vals))
    return out


def run(args, protocol) -> None:
    seed_everything(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / "metric.jsonl"
    stats_path = outdir / "subspace_stats.jsonl"
    bridge_path = outdir / "bridge_stats.jsonl"
    resume_checkpoint_path = None
    for path in (metrics_path, stats_path, bridge_path):
        if path.exists():
            path.unlink()
    cfg = OmegaConf.create(protocol)
    cfg.workdir = str(ROOT)
    cfg.dataset_root = args.dataset_root
    cfg.class_order = args.class_order
    if str(args.model_name).strip():
        cfg.model_name = str(args.model_name)
    if str(args.prompt_template).strip():
        cfg.prompt_template = str(args.prompt_template)
    cfg.task_num = args.task_num
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.train_batch_size = args.train_batch_size
    cfg.num_workers = args.num_workers
    cfg.lr = args.lr
    max_task_classes = max(int(cfg.initial_increment), int(cfg.increment))
    class_i_total_rank = int(args.g_rank) + int(0) * max_task_classes
    cfg.lora_rank = int(
        max(
            args.g_rank + args.i_rank,
            class_i_total_rank,
            args.ordinary_rank,
            args.text_rank,
        )
    )
    cfg.lora_mode = str(args.lora_mode)
    bridge_proj_g_rank = int(args.g_rank)
    bridge_proj_i_rank = int(args.i_rank)
    cfg.bridge_lora_rank = 0
    cfg.bridge_lora_mode = ""
    cfg.bridge_full_tune = False
    cfg.reset = False
    eval_prompt_templates = _parse_eval_prompt_templates(
        args.eval_prompt_templates, cfg.prompt_template
    )
    if isinstance(cfg.class_order, str):
        cfg.class_order = utils.get_class_order(str(Path(cfg.class_order)))
    with (outdir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "protocol": protocol,
                "lora_mode": cfg.lora_mode,
                "lora_rank": int(cfg.lora_rank),
                "bridge_lora_rank": int(cfg.bridge_lora_rank),
                "bridge_lora_mode": str(cfg.bridge_lora_mode),
                "eval_prompt_templates": eval_prompt_templates,
            },
            f,
            indent=2,
        )
    device = torch.device(args.device)
    model = load_model(cfg, device)
    model.to(device)
    _maybe_wrap_visual_dataparallel(model, bool(False))
    _disable_auto_merge(model)
    _set_text_lora_active_rank(model, int(args.text_rank))
    total_visual_blocks = 1 + max(
        [_visual_block_index(name) or 0 for name, _ in _iter_loda_mlp_modules(model)]
        + [_visual_block_index(name) or 0 for name, _ in _iter_loda_attn_modules(model)]
    )
    eval_transform = (
        _build_engine_square_transform(224)
        if bool(args.engine_square_transform)
        else model.transforms
    )
    train_transform = _build_train_transform(eval_transform, args)
    if (
        bool(args.engine_square_transform)
        or bool(args.train_random_aug)
        or bool(args.train_patch_mask)
    ):
        print(
            "[Transform] engine_square={0}".format(bool(args.engine_square_transform))
        )
        print("[Aug] train transform={0}".format(train_transform))
        print("[Aug] eval transform={0}".format(eval_transform))
    train_dataset, _ = build_cl_scenarios(
        cfg, is_train=True, transforms=train_transform
    )
    eval_dataset, class_names = build_cl_scenarios(
        cfg, is_train=False, transforms=eval_transform
    )
    model.classes_names = class_names
    tokens_all = _all_class_tokens(model, class_names, device)
    tokens_all_eval = (
        _all_class_tokens_from_templates(class_names, eval_prompt_templates, device)
        if str(args.eval_prompt_templates).strip()
        else None
    )
    if tokens_all_eval is not None:
        print(
            "[Eval templates] count={0} templates={1}".format(
                len(eval_prompt_templates), eval_prompt_templates
            )
        )
    bridge_alphas = _parse_bridge_depths(args.bridge_depths, device)
    bridge_age_mix_configs = _parse_bridge_age_mix_grid(str(""))
    bridge_class_mix_configs = _parse_bridge_class_mix_grid(
        str(args.bridge_class_mix_grid)
    )
    bridge_prior_configs = _parse_bridge_prior_grid(str(args.bridge_prior_grid))
    bridge_subset_sizes = _parse_bridge_subset_grid(str(""))
    bridge_temp_configs = _parse_bridge_temp_grid(str(args.bridge_temp_grid))
    bridge_visual_bias_configs = _parse_bridge_visual_bias_grid(
        str(args.bridge_visual_bias_grid)
    )
    bridge_visual_age_bias_configs = _parse_bridge_visual_age_bias_grid(str(""))
    bridge_age_bias_configs = _parse_bridge_age_bias_grid(
        str(args.bridge_age_bias_grid)
    )
    bridge_age_cap_bias_configs = _parse_bridge_age_cap_bias_grid(str(""))
    bridge_old_bias_configs = _parse_bridge_old_bias_grid(
        str(args.bridge_old_bias_grid)
    )
    btc_alphas = _parse_unit_depths("0.25,0.5,0.75", device, "btc-depths")
    feat_dim = int(_encode_text_tokens(model, tokens_all[:1]).shape[-1])
    num_total_classes = len(class_names)
    class_prompt_bank = None
    class_prompt_valid = None
    class_prompt_init_feat_bank = None
    prompt_width = int(model.model.token_embedding.weight.shape[-1])
    bridge_visual_proto_bank = torch.zeros(
        num_total_classes, feat_dim, device=device, dtype=torch.float32
    )
    bridge_depth_prior_bank = torch.full(
        (num_total_classes, int(bridge_alphas.numel())),
        1.0 / float(bridge_alphas.numel()),
        device=device,
        dtype=torch.float32,
    )
    bridge_proto_valid = torch.zeros(num_total_classes, device=device, dtype=torch.bool)
    old_stats: Dict[str, torch.Tensor] = {}
    freeze_bridge_priors = getattr(args, "bridge_prior_update", "freeze") == "freeze"
    frozen_prior_grids: dict[str, torch.Tensor] = {}
    frozen_temp_grids: dict[str, torch.Tensor] = {}
    g_memory: Dict[str, torch.Tensor] = {}
    shared_g_bank: Dict[str, dict] = {}
    start_task = 0
    print(
        "[DuLBE] shared rank={0} residual rank={1} text rank={2} KD={3} tau={4} intra={5} I-semantic={6}".format(
            args.g_rank,
            args.i_rank,
            args.text_rank,
            args.kd_weight,
            args.kd_tau,
            args.kd_intra_weight,
            args.i_semantic_weight,
        )
    )
    print(
        "[Bridge] route={0} eval={1} depths={2} start_epoch={3} eta={4} ce_rho={5} kd_kappa={6} age_mix_grid={7} class_mix_grid={8} prior_grid={9} subset_grid={10} temp_grid={11} visual_bias_grid={12} visual_age_bias_grid={13} age_bias_grid={14} age_cap_bias_grid={15} old_bias_grid={16}".format(
            bool(False),
            bool(True),
            [float(x) for x in bridge_alphas.detach().cpu().tolist()],
            1,
            0.5,
            0.5,
            1.0,
            len(bridge_age_mix_configs),
            len(bridge_class_mix_configs),
            len(bridge_prior_configs),
            len(bridge_subset_sizes),
            len(bridge_temp_configs),
            len(bridge_visual_bias_configs),
            len(bridge_visual_age_bias_configs),
            len(bridge_age_bias_configs),
            len(bridge_age_cap_bias_configs),
            len(bridge_old_bias_configs),
        )
    )
    print(
        "[DuLBE] target attention modules={0} | target MLP modules={1}".format(
            len(list(_iter_loda_attn_modules(model))),
            len(list(_iter_loda_mlp_modules(model))),
        )
    )
    use_expand_compress_g = bool(False)
    g_expand_rank = int(args.g_rank)
    for task_id in range(int(0), int(args.task_num)):
        use_task0_ordinary = task_id == 0 and (not bool(False))
        use_ordinary_task = bool(False) or use_task0_ordinary
        task0_pretrain_kd_active = use_task0_ordinary and float(0.0) > 0.0
        print("[Task {0}] start".format(task_id))
        model.adaptation(task_id, reset=False)
        _set_loda_branch(model, "g_only" if use_ordinary_task else "full")
        _set_text_lora_active_rank(model, int(args.text_rank))
        _zero_loda_B(model)
        block_start, block_end = _current_task_bounds(cfg, task_id)
        num_current_classes = int(block_end - block_start)
        teacher = None
        if task_id > 0 and args.kd_weight > 0 or False:
            teacher = copy.deepcopy(model).to(device)
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad_(False)
            _disable_auto_merge(teacher)
            _set_loda_branch(teacher, "full")
        task_train_dataset = train_dataset[task_id]
        bridge_pseudo_enabled = float(0.0) > 0.0 and task_id >= int(1)
        btc_enabled = float(0.0) > 0.0 and task_id >= int(0) and (not bool(False))
        indexed_task_train_dataset = task_train_dataset
        stat_loader = DataLoader(
            task_train_dataset,
            batch_size=int(args.train_batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
        )
        idx_cur = torch.as_tensor(
            cfg.class_order[block_start:block_end], device=device, dtype=torch.long
        )
        tokens_cur = tokens_all.index_select(0, idx_cur)
        prompt_cur = None
        task_prompt_param = None
        prompt_cur_base = None
        prompt_cur_init_feat = None
        s_train = None
        grad_train_for_record = None
        train_report = {}
        frozen_g_rank_for_train = 0
        if use_ordinary_task:
            trainable = _configure_ordinary_visual_trainable(
                model,
                int(args.ordinary_rank),
                train_text_lora=not bool(False),
                text_rank=int(args.text_rank),
            )
            ce_branch = "g_only"
        else:
            stage_t = time.perf_counter()
            s_train = _collect_visual_stats(
                model, stat_loader, device, int(args.stat_max_batches)
            )
            print(
                "[Task {0}] stats collected in {1:.1f}s".format(
                    task_id, time.perf_counter() - stage_t
                )
            )
            grad_train = None
            g_needs_grad_probe = False or str("old_grad") in (
                "old_projected_new_grad",
                "old_grad",
                "evolving_grad",
            )
            i_needs_grad_probe = str("old_complement_grad") in (
                "grad",
                "old_residual_grad",
                "old_complement_grad",
            )
            needs_grad_probe = True or True
            if True and task_id > 0:
                grad_limits = []
                grad_limits.append(int(args.g_grad_max_batches))
                grad_limits.append(int(args.i_grad_max_batches))
                positive_limits = [x for x in grad_limits if x > 0]
                grad_max_batches = min(positive_limits) if positive_limits else 0
                stage_t = time.perf_counter()
                print(
                    "[Task {0}] grad probe max_batches={1}".format(
                        task_id, grad_max_batches
                    )
                )
                grad_train = _collect_visual_ce_weight_grads(
                    model=model,
                    loader=stat_loader,
                    tokens_cur=tokens_cur,
                    prompt_cur=None,
                    prompt_cur_base=None,
                    prompt_cur_init_feat=None,
                    prompt_residual_scale=float(1.0),
                    device=device,
                    block_start=block_start,
                    max_batches=grad_max_batches,
                )
                grad_train_for_record = grad_train
                print(
                    "[Task {0}] grad probe collected in {1:.1f}s".format(
                        task_id, time.perf_counter() - stage_t
                    )
                )
            stage_t = time.perf_counter()
            train_report = _assign_loda_subspaces(
                model,
                old_stats,
                s_train,
                grad_train,
                int(args.g_rank),
                int(args.i_rank),
                float(0.001),
                task_id,
                g_mode=str("old_grad"),
                g_old_support_rank=int(128),
                g_old_support_multiplier=int(4),
                g_old_support_energy=float(0.0),
                i_old_support_rank=int(64),
                g_rank_mode=str("fixed"),
                g_rank_min=int(1),
                g_grad_candidate_multiplier=int(32),
                g_grad_score=str("weighted"),
                g_grad_weight=float(1.0),
                g_grad_energy_weight=float(0.0),
                i_mode=str("old_complement_grad"),
                i_candidate_multiplier=int(4),
                i_old_penalty=float(1.0),
                i_grad_weight=float(1.0),
                i_grad_energy_weight=float(0.0),
                g_memory=g_memory,
                g_evolve_momentum=float(1.0),
                update_g_memory=True,
                bridge_proj_g_rank=None,
                bridge_proj_i_rank=None,
            )
            visual_i_rank = int(args.i_rank)
            print(
                "[Task {0}] subspaces assigned in {1:.1f}s".format(
                    task_id, time.perf_counter() - stage_t
                )
            )
            trainable = _configure_loda_trainable(
                model,
                int(args.g_rank),
                int(visual_i_rank),
                train_text_lora=not bool(False),
                text_rank=int(args.text_rank),
                preserve_loda_ranks=False or int(0) > 0 or str("fixed") != "fixed",
                train_bridge_proj_gi=bool(False) and (not use_ordinary_task),
                bridge_proj_g_rank=None,
                bridge_proj_i_rank=None,
            )
            ce_branch = "full"
        ib_report = {}
        _clear_loda_g_ib(model)
        prompt_trainable = []
        if not trainable and (not prompt_trainable):
            raise RuntimeError("No DuLBE trainable B parameters found.")
        param_groups = []
        if trainable:
            visual_trainable, text_trainable, bridge_trainable = (
                _split_trainable_visual_text_bridge_lora(model, trainable)
            )
            if visual_trainable:
                param_groups.append(
                    {
                        "params": visual_trainable,
                        "lr": float(args.lr) * float(args.visual_lr_scale),
                    }
                )
            if bridge_trainable:
                param_groups.append(
                    {"params": bridge_trainable, "lr": float(args.lr) * float(1.0)}
                )
            if text_trainable:
                param_groups.append(
                    {
                        "params": text_trainable,
                        "lr": float(args.lr) * float(args.text_lr_scale),
                    }
                )
        if prompt_trainable:
            param_groups.append(
                {"params": prompt_trainable, "lr": float(args.lr) * float(1.0)}
            )
        optimizer = torch.optim.Adam(param_groups, lr=float(args.lr))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, int(args.epochs), eta_min=0.01 * float(args.lr)
        )
        tokens_seen_sep = None
        text_old_ref = None
        text_cur_ref = None
        text_seen_ref = None
        visual_rank_proto_ref = None
        kd_topm_indices = None
        if task_id > 0:
            kd_end = (
                int(block_end)
                if str(args.kd_scope) in ("seen", "topm")
                else int(block_start)
            )
            idx_old = torch.as_tensor(
                cfg.class_order[:kd_end], device=device, dtype=torch.long
            )
            tokens_old = tokens_all.index_select(0, idx_old)
            ref_model = teacher if teacher is not None else model
            prompt_old_ref = None
            prompt_old_base = None
            prompt_old_init = None
            text_old_ref = _encode_text_tokens(
                ref_model, tokens_old, None, None, None, float(1.0)
            )
            if str(args.kd_scope) == "topm":
                kd_topm_indices = _build_text_topm_indices(
                    text_old_ref, int(args.kd_top_m)
                ).to(device)
            if float(args.i_semantic_weight) > 0:
                idx_seen_sem = torch.as_tensor(
                    cfg.class_order[:block_end], device=device, dtype=torch.long
                )
                tokens_seen_sem = tokens_all.index_select(0, idx_seen_sem)
                prompt_seen_sem = None
                prompt_seen_base_sem = None
                prompt_seen_init_sem = None
                text_seen_ref = _encode_text_tokens(
                    ref_model, tokens_seen_sem, None, None, None, float(1.0)
                )
        btc_tokens_seen = None
        btc_visual_proto_seen = None
        btc_proto_valid_seen = None
        btc_target_offset = 0
        bridge_pseudo_text_bank = None
        agreement_current_visual_proto = None
        train_loader = DataLoader(
            indexed_task_train_dataset,
            batch_size=int(args.train_batch_size),
            shuffle=True,
            num_workers=int(args.num_workers),
        )
        bridge_visual_proto_cur = None
        bridge_depth_prior_cur = None
        bridge_class_route_cur = None
        for epoch in range(int(args.epochs)):
            agreement_visual_proto_seen = None
            agreement_text_seen = None
            agreement_this_epoch = (
                bool(False) and task_id >= int(1) and (epoch >= int(1))
            )
            btc_this_epoch = (
                bool(False)
                and epoch >= int(1)
                and (None is not None)
                and (None is not None)
                and (None is not None)
            )
            route_this_epoch = (
                bool(False)
                and task_id > 0
                and (epoch >= int(1))
                and (float(args.kd_weight) > 0)
            )
            epoch_kd_weight = float(args.kd_weight)
            epoch_kd_tau = float(args.kd_tau)
            epoch_kd_intra_weight = float(args.kd_intra_weight)
            losses = _train_one_epoch(
                model=model,
                teacher=teacher,
                loader=train_loader,
                tokens_cur=tokens_cur,
                prompt_cur=None,
                prompt_cur_base=None,
                prompt_cur_init_feat=None,
                prompt_residual_scale=float(1.0),
                text_old_ref=text_old_ref,
                text_cur_ref=None,
                text_seen_ref=text_seen_ref,
                visual_rank_proto_ref=None,
                kd_topm_indices=kd_topm_indices,
                device=device,
                block_start=block_start,
                optimizer=optimizer,
                kd_weight=epoch_kd_weight,
                tau=epoch_kd_tau,
                kd_norm=str("none"),
                kd_loss_type=str("kl"),
                kd_rank_tau=float(5.0),
                kd_rank_margin=float(0.0),
                kd_rank_weight=float(1.0),
                kd_bi_kl=bool(False),
                kd_class_weight=float(args.kd_class_weight),
                kd_class_tau=float(args.kd_class_tau),
                kd_intra_tau=float(args.kd_intra_tau),
                kd_intra_weight=epoch_kd_intra_weight,
                kd_intra_scope=str(args.kd_intra_scope),
                kd_conf_topq=float(args.kd_conf_topq),
                kd_conf_margin=float(args.kd_conf_margin),
                kd_conf_entropy_max=float(args.kd_conf_entropy_max),
                g_grad_surgery=str("none"),
                g_grad_surgery_eps=float(1e-12),
                visual_rank_weight=float(0.0),
                visual_rank_scale=float(10.0),
                visual_rank_tau=float(1.0),
                visual_rank_margin=float(0.0),
                i_semantic_weight=float(args.i_semantic_weight),
                i_semantic_tau=float(args.i_semantic_tau),
                i_semantic_norm=str(args.i_semantic_norm),
                bridge_pseudo_text_bank=None,
                bridge_pseudo_weight=0.0,
                bridge_pseudo_loss=str("classmask"),
                btc_tokens_seen=None,
                btc_visual_proto_seen=None,
                btc_proto_valid_seen=None,
                btc_alphas=None,
                btc_weight=0.0,
                btc_teacher_scale=float(10.0),
                btc_student_scale=float(10.0),
                btc_mix_tau=float(2.0),
                btc_kl_tau=float(1.0),
                btc_ema_momentum=float(0.99),
                btc_target_offset=int(0),
                btc_target=str("text"),
                ce_branch=ce_branch,
                bridge_route_enabled=False,
                bridge_alphas=bridge_alphas,
                bridge_visual_proto_cur=bridge_visual_proto_cur,
                bridge_class_route_cur=bridge_class_route_cur,
                bridge_route_gamma=float(1.0),
                bridge_class_eta=float(0.5),
                bridge_ce_rho=float(0.5),
                bridge_kd_kappa=float(1.0),
                agreement_visual_proto_seen=None,
                agreement_text_seen=None,
                agreement_scale=float(10.0),
                agreement_beta=float(0.1),
                agreement_ce_floor=float(0.25),
                agreement_kd_gamma=float(1.0),
                agreement_kd_mode=str("boost"),
                agreement_kd_global=float(0.0),
                agreement_kd_topq=float(0.3),
                agreement_ce_mode=str("full"),
                tokens_seen_sep=None,
                block_end=block_end,
                i_sep_weight=float(0.0),
                class_i_rank=int(0),
                class_i_sep_weight=float(0.0),
                class_i_last_n=int(0),
                total_visual_blocks=int(total_visual_blocks),
                frozen_g_rank=int(0),
            )
            scheduler.step()
            print(
                "[Task {0}] epoch {1}/{2} loss={3:.4f} ce={4:.4f} kd={5:.4f} intra={6:.4f} i_sem={7:.4f}".format(
                    task_id,
                    epoch + 1,
                    args.epochs,
                    losses["loss"],
                    losses["ce"],
                    losses["kd"],
                    losses["kd_intra"],
                    losses["i_sem"],
                )
            )
        expand_finalized = False
        bridge_prior_grid_banks: dict[str, torch.Tensor] = {}
        bridge_temp_grid_banks: dict[str, torch.Tensor] = {}
        bridge_temp_grid_weights: dict[str, torch.Tensor] = {}
        bridge_visual_proto_cur = _compute_task_visual_prototypes(
            model=model,
            loader=stat_loader,
            device=device,
            block_start=block_start,
            num_classes=block_end - block_start,
            branch=ce_branch,
        )
        bridge_visual_proto_bank[block_start:block_end] = (
            bridge_visual_proto_cur.detach()
        )
        bridge_proto_valid[block_start:block_end] = True
        idx_seen = torch.as_tensor(
            cfg.class_order[:block_end], device=device, dtype=torch.long
        )
        tokens_seen_train = _select_class_tokens(tokens_all, idx_seen)
        prompt_seen = None
        tokens_seen = (
            _select_class_tokens(tokens_all_eval, idx_seen)
            if tokens_all_eval is not None
            else tokens_seen_train
        )
        prompt_seen_base = None
        prompt_seen_init = None
        bridge_depth_loss_seen = _compute_bridge_depth_loss_from_prototypes(
            model=model,
            tokens_seen=tokens_seen,
            prompt_seen=None,
            prompt_seen_base=None,
            prompt_seen_init_feat=None,
            prompt_residual_scale=float(1.0),
            visual_proto_seen=bridge_visual_proto_bank[:block_end],
            alphas=bridge_alphas,
        )
        bridge_depth_prior_seen = _prior_from_depth_loss(
            bridge_depth_loss_seen,
            float(args.bridge_pi_beta),
            float(args.bridge_pi_smooth),
        )
        old_prior_snapshot = bridge_depth_prior_bank[:block_start].clone()
        if not freeze_bridge_priors:
            bridge_depth_prior_bank[:block_end] = bridge_depth_prior_seen.detach()
        bridge_depth_loss_cur = _compute_bridge_depth_loss_seen_global(
            model=model,
            loader=stat_loader,
            tokens_seen=tokens_seen,
            prompt_seen=None,
            prompt_seen_base=None,
            prompt_seen_init_feat=None,
            prompt_residual_scale=float(1.0),
            visual_proto_seen=bridge_visual_proto_bank[:block_end],
            device=device,
            block_start=block_start,
            block_end=block_end,
            alphas=bridge_alphas,
            branch=ce_branch,
        )
        bridge_depth_prior_cur = _prior_from_depth_loss(
            bridge_depth_loss_cur,
            float(args.bridge_pi_beta),
            float(args.bridge_pi_smooth),
        )
        bridge_depth_prior_bank[block_start:block_end] = bridge_depth_prior_cur.detach()
        for label, grid_beta, grid_smooth in bridge_prior_configs:
            grid_prior_seen = _prior_from_depth_loss(
                bridge_depth_loss_seen, beta=float(grid_beta), smooth=float(grid_smooth)
            )
            if freeze_bridge_priors:
                if label not in frozen_prior_grids:
                    frozen_prior_grids[label] = bridge_depth_prior_bank.clone()
                grid_prior_bank = frozen_prior_grids[label][:block_end]
            else:
                grid_prior_bank = grid_prior_seen.detach().clone()
            grid_prior_cur = _prior_from_depth_loss(
                bridge_depth_loss_cur, beta=float(grid_beta), smooth=float(grid_smooth)
            )
            grid_prior_bank[block_start:block_end] = grid_prior_cur.detach()
            bridge_prior_grid_banks[label] = grid_prior_bank
        if bridge_temp_configs:
            temp_depth_weights = {
                label: _bridge_depth_logit_weight(bridge_alphas, eta_v, power).to(
                    device=device
                )
                for label, eta_v, power in bridge_temp_configs
            }
            temp_depth_loss_seen_map = _compute_bridge_depth_loss_from_prototypes_multi(
                model=model,
                tokens_seen=tokens_seen,
                prompt_seen=None,
                prompt_seen_base=None,
                prompt_seen_init_feat=None,
                prompt_residual_scale=float(1.0),
                visual_proto_seen=bridge_visual_proto_bank[:block_end],
                alphas=bridge_alphas,
                depth_logit_weights=temp_depth_weights,
            )
            temp_depth_loss_cur_map = _compute_bridge_depth_loss_seen_global_multi(
                model=model,
                loader=stat_loader,
                tokens_seen=tokens_seen,
                prompt_seen=None,
                prompt_seen_base=None,
                prompt_seen_init_feat=None,
                prompt_residual_scale=float(1.0),
                visual_proto_seen=bridge_visual_proto_bank[:block_end],
                device=device,
                block_start=block_start,
                block_end=block_end,
                alphas=bridge_alphas,
                branch=ce_branch,
                depth_logit_weights=temp_depth_weights,
            )
            for label, depth_weight in temp_depth_weights.items():
                temp_prior_seen = _prior_from_depth_loss(
                    temp_depth_loss_seen_map[label],
                    beta=float(args.bridge_pi_beta),
                    smooth=float(args.bridge_pi_smooth),
                )
                if freeze_bridge_priors:
                    if label not in frozen_temp_grids:
                        frozen_temp_grids[label] = bridge_depth_prior_bank.clone()
                    temp_prior_bank = frozen_temp_grids[label][:block_end]
                else:
                    temp_prior_bank = temp_prior_seen.detach().clone()
                temp_prior_cur = _prior_from_depth_loss(
                    temp_depth_loss_cur_map[label],
                    beta=float(args.bridge_pi_beta),
                    smooth=float(args.bridge_pi_smooth),
                )
                temp_prior_bank[block_start:block_end] = temp_prior_cur.detach()
                bridge_temp_grid_banks[label] = temp_prior_bank
                bridge_temp_grid_weights[label] = depth_weight.detach()
        if freeze_bridge_priors:
            assert torch.equal(
                old_prior_snapshot, bridge_depth_prior_bank[:block_start]
            ), "Old-class bridge priors must remain frozen."
        print("[Bridge prior] mode={0} old_classes={1} new_classes={2}".format(
            "freeze" if freeze_bridge_priors else "reestimate",
            block_start, block_end - block_start,
        ))
        bridge_class_route_cur = (
            (bridge_depth_prior_cur * (1.0 - bridge_alphas).view(1, -1))
            .sum(dim=-1)
            .detach()
        )
        bridge_record = {
            "task": int(task_id),
            "class_indices": list(range(int(block_start), int(block_end))),
            "depths": [float(x) for x in bridge_alphas.detach().cpu().tolist()],
            "depth_prior": bridge_depth_prior_cur.detach().cpu().tolist(),
            "class_route": bridge_class_route_cur.detach().cpu().tolist(),
            "class_route_mean": float(bridge_class_route_cur.mean().item()),
            "seen_class_route_mean": float(
                (
                    bridge_depth_prior_bank[:block_end]
                    * (1.0 - bridge_alphas).view(1, -1)
                )
                .sum(dim=-1)
                .mean()
                .item()
            ),
        }
        with bridge_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(bridge_record) + "\n")
        print(
            "[Bridge record] task={0} class_route_mean={1:.3f}".format(
                task_id, bridge_record["class_route_mean"]
            )
        )
        metric_text = _eval_text_only_cil(
            model=model,
            eval_dataset=eval_dataset,
            tokens_all=tokens_all,
            eval_tokens_all=tokens_all_eval,
            prompt_seen=None,
            prompt_seen_init_feat=None,
            prompt_residual_scale=float(1.0),
            class_order=list(cfg.class_order),
            task_id=task_id,
            cfg=cfg,
            device=device,
        )
        metric = metric_text
        num_classes_eval = _seen_class_count(cfg, task_id)
        if not bool(bridge_proto_valid[:num_classes_eval].all().item()):
            raise RuntimeError(
                "Bridge evaluation requested before all seen class prototypes were recorded."
            )
        metric_bridge = _eval_bridge_cil(
            model=model,
            eval_dataset=eval_dataset,
            tokens_all=tokens_all,
            eval_tokens_all=tokens_all_eval,
            prompt_seen=None,
            prompt_seen_init_feat=None,
            prompt_residual_scale=float(1.0),
            class_order=list(cfg.class_order),
            visual_proto_bank=bridge_visual_proto_bank,
            depth_prior_bank=bridge_depth_prior_bank,
            alphas=bridge_alphas,
            task_id=task_id,
            cfg=cfg,
            device=device,
            age_mix_configs=bridge_age_mix_configs,
            class_mix_configs=bridge_class_mix_configs,
            visual_bias_configs=bridge_visual_bias_configs,
            visual_age_bias_configs=bridge_visual_age_bias_configs,
            age_bias_configs=bridge_age_bias_configs,
            age_cap_bias_configs=bridge_age_cap_bias_configs,
            old_bias_configs=bridge_old_bias_configs,
            prior_grid_banks=bridge_prior_grid_banks,
            temp_grid_banks=bridge_temp_grid_banks,
            temp_grid_weights=bridge_temp_grid_weights,
            subset_sizes=bridge_subset_sizes,
        )
        metric = metric_bridge
        metric["text_acc"] = metric_text["acc"]
        metric["text_acc_per_task"] = metric_text["acc_per_task"]
        metric["eval_mode"] = "bridge"
        metric = _select_prediction(metric, args)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metric) + "\n")
        eval_label = "BRIDGE-CIL"
        print(
            "[{0}] after_task{1} acc={2:.2f} acc_per_task={3}".format(
                "BRIDGE-CIL",
                task_id,
                metric["acc"],
                [round(x, 2) for x in metric["acc_per_task"]],
            )
        )
        print(
            "[TEXT reference] after_task{0} acc={1:.2f} acc_per_task={2}".format(
                task_id,
                metric_text["acc"],
                [round(x, 2) for x in metric_text["acc_per_task"]],
            )
        )
        if metric.get("age_mix"):
            best_label, best_mix = max(
                metric["age_mix"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[AGE-MIX best] after_task{0} {1} acc={2:.2f} acc_per_task={3}".format(
                    task_id,
                    best_label,
                    best_mix["acc"],
                    [round(x, 2) for x in best_mix["acc_per_task"]],
                )
            )
        if metric.get("prior_grid"):
            best_label, best_prior = max(
                metric["prior_grid"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[PRIOR-GRID best] after_task{0} {1} acc={2:.2f} acc_per_task={3}".format(
                    task_id,
                    best_label,
                    best_prior["acc"],
                    [round(x, 2) for x in best_prior["acc_per_task"]],
                )
            )
        if metric.get("temp_grid"):
            best_label, best_temp = max(
                metric["temp_grid"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[TEMP-GRID best] after_task{0} {1} acc={2:.2f} acc_per_task={3}".format(
                    task_id,
                    best_label,
                    best_temp["acc"],
                    [round(x, 2) for x in best_temp["acc_per_task"]],
                )
            )
        if metric.get("visual_bias"):
            best_label, best_bias = max(
                metric["visual_bias"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[VISUAL-BIAS best] after_task{0} {1} acc={2:.2f} acc_per_task={3}".format(
                    task_id,
                    best_label,
                    best_bias["acc"],
                    [round(x, 2) for x in best_bias["acc_per_task"]],
                )
            )
        if metric.get("visual_bias_age_bias"):
            best_label, best_bias = max(
                metric["visual_bias_age_bias"].items(),
                key=lambda kv: float(kv[1]["acc"]),
            )
            print(
                "[VISUAL-BIAS-AGE best] after_task{0} {1} acc={2:.2f} gamma={3:.3f} acc_per_task={4}".format(
                    task_id,
                    best_label,
                    best_bias["acc"],
                    best_bias.get("gamma", 0.0),
                    [round(x, 2) for x in best_bias["acc_per_task"]],
                )
            )
        if metric.get("visual_bias_age_cap_bias"):
            best_label, best_bias = max(
                metric["visual_bias_age_cap_bias"].items(),
                key=lambda kv: float(kv[1]["acc"]),
            )
            print(
                "[VISUAL-BIAS-AGECAP best] after_task{0} {1} acc={2:.2f} gamma={3:.3f} cap={4:.1f} acc_per_task={5}".format(
                    task_id,
                    best_label,
                    best_bias["acc"],
                    best_bias.get("gamma", 0.0),
                    best_bias.get("cap", 0.0),
                    [round(x, 2) for x in best_bias["acc_per_task"]],
                )
            )
        if metric.get("visual_bias_old_bias"):
            best_label, best_bias = max(
                metric["visual_bias_old_bias"].items(),
                key=lambda kv: float(kv[1]["acc"]),
            )
            print(
                "[VISUAL-BIAS-OLD best] after_task{0} {1} acc={2:.2f} gamma={3:.3f} acc_per_task={4}".format(
                    task_id,
                    best_label,
                    best_bias["acc"],
                    best_bias.get("gamma", 0.0),
                    [round(x, 2) for x in best_bias["acc_per_task"]],
                )
            )
        if metric.get("age_bias"):
            best_label, best_bias = max(
                metric["age_bias"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[AGE-BIAS best] after_task{0} {1} acc={2:.2f} acc_per_task={3}".format(
                    task_id,
                    best_label,
                    best_bias["acc"],
                    [round(x, 2) for x in best_bias["acc_per_task"]],
                )
            )
        if metric.get("prior_age_bias"):
            best_label, best_bias = max(
                metric["prior_age_bias"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[PRIOR-AGE best] after_task{0} {1} acc={2:.2f} gamma={3:.3f} acc_per_task={4}".format(
                    task_id,
                    best_label,
                    best_bias["acc"],
                    best_bias.get("gamma", 0.0),
                    [round(x, 2) for x in best_bias["acc_per_task"]],
                )
            )
        if metric.get("prior_old_bias"):
            best_label, best_bias = max(
                metric["prior_old_bias"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[PRIOR-OLD best] after_task{0} {1} acc={2:.2f} gamma={3:.3f} acc_per_task={4}".format(
                    task_id,
                    best_label,
                    best_bias["acc"],
                    best_bias.get("gamma", 0.0),
                    [round(x, 2) for x in best_bias["acc_per_task"]],
                )
            )
        if metric.get("class_mix"):
            best_label, best_mix = max(
                metric["class_mix"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[CLASS-MIX best] after_task{0} {1} acc={2:.2f} beta_mean={3:.3f} acc_per_task={4}".format(
                    task_id,
                    best_label,
                    best_mix["acc"],
                    best_mix.get("beta_mean", 0.0),
                    [round(x, 2) for x in best_mix["acc_per_task"]],
                )
            )
        if metric.get("class_mix_age_bias"):
            best_label, best_mix = max(
                metric["class_mix_age_bias"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[CLASS-MIX-AGE best] after_task{0} {1} acc={2:.2f} beta_mean={3:.3f} gamma={4:.3f} acc_per_task={5}".format(
                    task_id,
                    best_label,
                    best_mix["acc"],
                    best_mix.get("beta_mean", 0.0),
                    best_mix.get("gamma", 0.0),
                    [round(x, 2) for x in best_mix["acc_per_task"]],
                )
            )
        if metric.get("class_mix_old_bias"):
            best_label, best_mix = max(
                metric["class_mix_old_bias"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[CLASS-MIX-OLD best] after_task{0} {1} acc={2:.2f} beta_mean={3:.3f} gamma={4:.3f} acc_per_task={5}".format(
                    task_id,
                    best_label,
                    best_mix["acc"],
                    best_mix.get("beta_mean", 0.0),
                    best_mix.get("gamma", 0.0),
                    [round(x, 2) for x in best_mix["acc_per_task"]],
                )
            )
        if metric.get("class_mix_age_old_bias"):
            best_label, best_mix = max(
                metric["class_mix_age_old_bias"].items(),
                key=lambda kv: float(kv[1]["acc"]),
            )
            print(
                "[CLASS-MIX-AGE-OLD best] after_task{0} {1} acc={2:.2f} beta_mean={3:.3f} age_gamma={4:.3f} old_gamma={5:.3f} acc_per_task={6}".format(
                    task_id,
                    best_label,
                    best_mix["acc"],
                    best_mix.get("beta_mean", 0.0),
                    best_mix.get("age_gamma", 0.0),
                    best_mix.get("old_gamma", 0.0),
                    [round(x, 2) for x in best_mix["acc_per_task"]],
                )
            )
        if metric.get("old_bias"):
            best_label, best_bias = max(
                metric["old_bias"].items(), key=lambda kv: float(kv[1]["acc"])
            )
            print(
                "[OLD-BIAS best] after_task{0} {1} acc={2:.2f} gamma={3:.3f} acc_per_task={4}".format(
                    task_id,
                    best_label,
                    best_bias["acc"],
                    best_bias.get("gamma", 0.0),
                    [round(x, 2) for x in best_bias["acc_per_task"]],
                )
            )
        merge_report = {}
        use_response_merge = bool(False) and (not use_ordinary_task)
        merge_report = _merge_loda_into_visual(
            model,
            g_response_compatible=False,
            g_response_gamma=float(1.0),
            g_response_rho=float(1.0),
        )
        if use_ordinary_task:
            stage_t = time.perf_counter()
            s_record = _collect_visual_stats(
                model, stat_loader, device, int(args.stat_max_batches)
            )
            print(
                "[Task {0}] record stats collected in {1:.1f}s".format(
                    task_id, time.perf_counter() - stage_t
                )
            )
            record_report = {}
        else:
            stage_t = time.perf_counter()
            s_record = _collect_visual_stats(
                model, stat_loader, device, int(args.stat_max_batches)
            )
            print(
                "[Task {0}] record stats collected in {1:.1f}s".format(
                    task_id, time.perf_counter() - stage_t
                )
            )
            if False or bool(args.fast_record_report):
                record_report = {}
            else:
                stage_t = time.perf_counter()
                record_report = _assign_loda_subspaces(
                    model,
                    old_stats,
                    s_record,
                    grad_train_for_record,
                    int(args.g_rank),
                    int(args.i_rank),
                    float(0.001),
                    task_id,
                    g_mode=str("old_grad"),
                    g_old_support_rank=int(128),
                    g_old_support_multiplier=int(4),
                    g_old_support_energy=float(0.0),
                    i_old_support_rank=int(64),
                    g_rank_mode=str("fixed"),
                    g_rank_min=int(1),
                    g_grad_candidate_multiplier=int(32),
                    g_grad_score=str("weighted"),
                    g_grad_weight=float(1.0),
                    g_grad_energy_weight=float(0.0),
                    i_mode=str("old_complement_grad"),
                    i_candidate_multiplier=int(4),
                    i_old_penalty=float(1.0),
                    i_grad_weight=float(1.0),
                    i_grad_energy_weight=float(0.0),
                    g_memory=g_memory,
                    g_evolve_momentum=float(1.0),
                    update_g_memory=False,
                )
                print(
                    "[Task {0}] record subspace report assigned in {1:.1f}s".format(
                        task_id, time.perf_counter() - stage_t
                    )
                )
        _update_old_stats(old_stats, s_record)
        stat_record = {
            "task": task_id,
            "record_stats_stage": "post",
            "train_subspace_summary": _mean_report(train_report),
            "record_subspace_summary": _mean_report(record_report),
            "g_response_merge_summary": _mean_report(merge_report),
            "train_subspace_per_layer": train_report,
            "record_subspace_per_layer": record_report,
            "g_response_merge_per_layer": merge_report,
        }
        with stats_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(stat_record) + "\n")
        print("[DuLBE train stats] {0}".format(stat_record["train_subspace_summary"]))
        print("[DuLBE record stats] {0}".format(stat_record["record_subspace_summary"]))
        del teacher
        torch.cuda.empty_cache()
    rows = [
        json.loads(line)
        for line in metrics_path.read_text().splitlines()
        if line.strip()
    ]
    summary = {
        "last": rows[-1]["acc"],
        "avg": float(np.mean([r["acc"] for r in rows])),
        "acc": [r["acc"] for r in rows],
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("[Done] last={0:.4f} avg={1:.4f}".format(summary["last"], summary["avg"]))


def _select_prediction(metric, args):
    selected = metric[args.prediction_head][args.prediction_key]
    return {
        "task": metric["task"],
        "num_classes_eval": metric["num_classes_eval"],
        "num_samples": metric["num_samples"],
        "acc": selected["acc"],
        "acc_per_task": selected["acc_per_task"],
        "text_acc": metric["text_acc"],
        "prediction_head": args.prediction_head,
        "prediction_key": args.prediction_key,
    }
