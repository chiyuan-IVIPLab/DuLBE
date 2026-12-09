from omegaconf import DictConfig

import clip
import torch
import torch.nn as nn
import types
from torch.nn import functional as F

from loraclip import lora_clip
from .utils import get_class_ids_per_task, get_class_names


def forward_clip(self, image, text, return_feature=False):
    image_features = self.encode_image(image)
    text_features = self.encode_text(text)

    image_features = image_features / image_features.norm(dim=1, keepdim=True)
    text_features = text_features / text_features.norm(dim=1, keepdim=True)

    logit_scale = self.logit_scale.exp()
    logits_per_image = logit_scale * image_features @ text_features.t()
    logits_per_text = logits_per_image.t()

    if return_feature:
        return logits_per_image, logits_per_text, image_features, text_features

    return logits_per_image, logits_per_text


class VisionClassifier(nn.Module):
    def __init__(self, in_features, num_classes, weight_init=None, activation=None):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes, bias=False)
        self.fc = nn.Parameter(self.fc.weight.data)
        if weight_init is not None:
            self.fc.data = weight_init
        if activation is not None:
            self.activation = activation
        else:
            self.activation = nn.Identity()

    def add_weight(self, weight):
        self.fc = nn.Parameter(torch.cat([self.fc, weight], dim=0))

    def set_weight(self, weight):
        self.fc = nn.Parameter(weight)

    def forward(self, x):
        x = F.normalize(x, p=2, dim=-1)
        weight = F.normalize(self.fc, p=2, dim=-1)
        x = F.linear(x, weight)
        x = self.activation(x)
        return x


class ClassIncrementalCLIP(nn.Module):
    def __init__(self, cfg, device, jit=False):
        super().__init__()
        self.cfg = cfg
        self.prompt_template = cfg.prompt_template
        self.device = device

        self.class_ids_per_task = list(get_class_ids_per_task(cfg))

        self.model, self.transforms = lora_clip.load(
            cfg.model_name,
            device=device,
            jit=jit,
            r=cfg.lora_rank,
            lora_mode=cfg.lora_mode,
            bridge_r=int(getattr(cfg, "bridge_lora_rank", 0)),
            bridge_lora_mode=str(getattr(cfg, "bridge_lora_mode", "")),
            bridge_full_tune=bool(getattr(cfg, "bridge_full_tune", False)),
        )
        self.model.forward = types.MethodType(forward_clip, self.model)

        self.seen_ids = []
        self.text_tokens = None
        self.all_text_tokens = None
        self.current_task = -1

    def cur_text_features(self):
        text_features = self.model.encode_text(self.text_tokens)
        return text_features / text_features.norm(dim=1, keepdim=True)

    def forward(
        self, image, test=False, all_test=False, return_feature=False, replay=None
    ):
        if test:
            with torch.no_grad():
                tokens = (
                    self.all_text_tokens
                    if all_test and self.all_text_tokens is not None
                    else self.text_tokens
                )
                if return_feature:
                    logits_per_image, _, image_features, text_features = self.model(
                        image,
                        tokens,
                        return_feature=True,
                    )
                    probs = logits_per_image.softmax(dim=-1)
                    return probs, image_features, text_features

                logits_per_image, _ = self.model(image, tokens)
                return logits_per_image.softmax(dim=-1)

        if return_feature:
            _, _, image_features, text_features = self.model(
                image,
                self.text_tokens,
                return_feature=True,
            )
            return image_features, text_features

        if replay is not None:
            logits_per_image, _ = self.model(image, self.text_tokens)
            text_features_for_replay = self.model.encode_text(self.text_tokens)
            text_features_for_replay = (
                text_features_for_replay
                / text_features_for_replay.norm(dim=1, keepdim=True)
            )
            replay_features = replay / replay.norm(dim=1, keepdim=True)
            replay_logits = 100 * replay_features @ text_features_for_replay.t()
            return logits_per_image, replay_logits

        logits_per_image, _ = self.model(image, self.text_tokens)
        return logits_per_image

    def adaptation(self, task_id: int, reset=False):
        if reset and self.current_task >= 0 and hasattr(self, "_reset_lora"):
            self._reset_lora()

        new_ids = self.class_ids_per_task[task_id]
        self.seen_ids += new_ids

        class_names = get_class_names(self.classes_names, self.seen_ids)
        self.text_tokens = clip.tokenize(
            [self.prompt_template.format(c) for c in class_names]
        ).to(self.device)

        self.all_text_tokens = clip.tokenize(
            [self.prompt_template.format(c) for c in self.classes_names]
        ).to(self.device)

        self.current_task += 1


def load_model(cfg: DictConfig, device: torch.device) -> nn.Module:
    if cfg.scenario == "class":
        return ClassIncrementalCLIP(cfg, device)
    raise ValueError(
        f"""
            `{cfg.scenarios}` is not a valid scenario,
            Please choose from ['class', "domain', 'task-agnostic']
        """
    )
