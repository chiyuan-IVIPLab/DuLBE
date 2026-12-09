"""The seven dataset loaders used by the eight uniform CIL benchmarks."""

import os

from continuum import ClassIncremental
from continuum.datasets import (
    CIFAR100,
    CUB200,
    Food101,
    ImageFolderDataset,
    ImageNet100,
)

from .utils import get_dataset_class_names


class SplitFolders(ImageFolderDataset):
    """ImageFolder with the historical train/test directory convention."""

    def get_data(self):
        self.data_path = os.path.join(self.data_path, "train" if self.train else "test")
        return super().get_data()


def build_cl_scenarios(cfg, is_train, transforms):
    if cfg.dataset == "cifar100":
        dataset = CIFAR100(data_path=cfg.dataset_root, download=True, train=is_train)
        names = dataset.dataset.classes
    elif cfg.dataset == "cub200":
        dataset = CUB200(cfg.dataset_root, train=is_train)
        names = get_dataset_class_names(cfg.workdir, cfg.dataset)
    elif cfg.dataset == "food101":
        dataset = Food101(cfg.dataset_root, train=is_train)
        names = get_dataset_class_names(cfg.workdir, cfg.dataset)
    elif cfg.dataset == "imagenet100":
        subset = "train_100.txt" if is_train else "val_100.txt"
        dataset = ImageNet100(
            cfg.dataset_root,
            train=is_train,
            data_subset=os.path.join(cfg.workdir, "class_orders", subset),
        )
        names = get_dataset_class_names(cfg.workdir, cfg.dataset)
    elif cfg.dataset in ("imagenet_R", "sun", "cars"):
        dataset = SplitFolders(cfg.dataset_root, train=is_train)
        names = get_dataset_class_names(cfg.workdir, cfg.dataset)
    else:
        raise ValueError("Unsupported dataset: " + cfg.dataset)
    scenario = ClassIncremental(
        dataset,
        initial_increment=cfg.initial_increment,
        increment=cfg.increment,
        transformations=transforms.transforms,
        class_order=cfg.class_order,
    )
    return scenario, names
