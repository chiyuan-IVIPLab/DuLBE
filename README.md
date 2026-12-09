# DuLBE (AAAI 2027)

**Dual-Mode Low-Rank Learner with Bridge-Prototype Ensemble for Vision-Language Class-Incremental Learning.**

One training entry point and eight fixed configurations. No datasets, checkpoints,
experiment logs, hyperparameter searches, or ablation scripts are included.

## Installation

The historical experiments used Python 3.8.20, PyTorch 2.4.1, torchvision 0.19.1,
CUDA 12.1, and OpenCLIP 1.3.0.

```bash
conda create -n dulbe python=3.8 -y
conda activate dulbe
pip install -r requirements.txt
```

Setting A uses OpenAI CLIP ViT-B/16. Setting B uses OpenCLIP ViT-B/16
`laion400m_e32`. Weights download automatically; alternatively pass a compatible
plain state dict with `--weights /path/to/weights.pt`. Setting-B weights are
exported to `~/.cache/dulbe/` on first use.

## Datasets

All JSON files deliberately leave `dataset_root` and `model_path` empty.
Pass paths at runtime or fill in these fields. Download data separately:

| Data | Download / required split |
| --- | --- |
| CIFAR-100 | [Official archive](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz); downloaded automatically into the provided root if absent |
| CUB-200-2011 | [Caltech download](https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz) |
| ImageNet-R | [Dataset](https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar), with [RAPF's train/test split](https://github.com/linlany/RAPF/blob/main/imgr_split/imgr_train_test_split.txt) |
| ImageNet-100 | [ILSVRC 2012](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php); use the supplied `class_orders/train_100.txt` and `val_100.txt` lists |
| Cars-100 | [ENGINE archive](https://drive.google.com/file/d/1D8ReAuOPenWi6SMNUrOZhbm6ViyhDHbL/view), [upstream instructions](https://github.com/LAMDA-CL/ICCV25-ENGINE#-requirements) |
| SUN-300 | [ENGINE archive](https://njuedu-my.sharepoint.cn/:u:/g/personal/ky2409911_365_nju_edu_cn/EcQq1-1pFulKstYtdknB4O8BGo0hnlDRarAwB4wFEgkx0Q?e=YZ0xYV), [upstream instructions](https://github.com/LAMDA-CL/ICCV25-ENGINE#-requirements) |
| Food-100 | [Food-101 archive](https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz); the supplied class order selects ENGINE's 100-class subset. [ENGINE data reference](https://github.com/LAMDA-CL/ICCV25-ENGINE#-requirements) |

Expected paths:

```text
cifar100/cifar-100-python/...
cub200/CUB_200_2011/{images,images.txt,image_class_labels.txt,train_test_split.txt,...}
imagenet100/{train,val}/<synset>/...
imagenet-r/{train,test}/<synset>/...
sun/{train,test}/<class>/...
cars/{train,test}/<class>/...
food101/food-101/{images,meta}/...
```

For ImageNet-R, arrange images according to the linked split, naming the test
folder `test`. Keep class folders and their alphabetical ordering unchanged.
SUN/Cars must use the ENGINE subsets, rather than the full original datasets.
Class orders are embedded in the JSON files; class names and ImageNet subset
lists are the only additional protocol assets.

## Run

From the repository root:

```bash
# Setting A: OpenAI CLIP
python train.py --config configs/a_cifar100.json --data-root /path/to/cifar100 --gpu 0
python train.py --config configs/a_cub200.json --data-root /path/to/cub200 --gpu 0
python train.py --config configs/a_imagenetr.json --data-root /path/to/imagenet-r --gpu 0
python train.py --config configs/a_imagenet100.json --data-root /path/to/imagenet100 --gpu 0

# Setting B: OpenCLIP
python train.py --config configs/b_cifar100.json --data-root /path/to/cifar100 --gpu 0
python train.py --config configs/b_sun300.json --data-root /path/to/sun --gpu 0
python train.py --config configs/b_cars100.json --data-root /path/to/cars --gpu 0
python train.py --config configs/b_food100.json --data-root /path/to/food101 --gpu 0
```

Use `--dry-run` to inspect the effective configuration without loading a model
or requiring datasets. Outputs go to `outputs/<config>/`; use `--output` to
choose another directory. Existing results are not overwritten.
`metric.jsonl` and `summary.json` report the prediction head fixed in that JSON,
not the best head selected using test labels at runtime.

## Historical references

These are the highest final accuracies located in the local uniform 10-task
records for each benchmark, including their fixed prediction calibration.
Avg is the mean accuracy across the ten stages from the **same** configuration.
They are historical references, not a claim that all eight cleaned runs have
already been rerun. Each JSON retains its source experiment identifier.

The cleaned CIFAR-A runner has been checked through the first two tasks:
98.50% and 96.10%, matching the historical run, including per-task and text-head
accuracies. All eight dataset loaders were checked against the historical code
for identical train/test samples, labels, and class orders. Bridge calculations
and a training-step parameter-update comparison also match the historical code.

| Setting | Dataset | Avg (%) | Last (%) |
| --- | --- | ---: | ---: |
| A | CIFAR-100 | 89.5049 | 84.2100 |
| A | CUB-200 | 84.8656 | 79.9620 |
| A | ImageNet-R | 88.3567 | 84.2167 |
| A | ImageNet-100 | 88.0688 | 80.0800 |
| B | CIFAR-100 | 90.0143 | 84.4800 |
| B | SUN-300 | 86.4705 | 79.9400 |
| B | Cars-100 | 93.6745 | 89.5420 |
| B | Food-100 | 91.3412 | 86.6520 |

The fixed settings preserve historical differences: CUB uses shared/residual
rank 4/8, ImageNet-100 uses 1/32, and the others use 1/8. SUN, Cars, and Food
also retain their historical I-semantic term (`i_semantic_weight=0.05`).
These configurations reproduce the located experiments rather than silently
replacing their settings with a common default.

Some paper-table entries have not yet been matched to local complete runs.
For ImageNet-R, the historical summary says 84.32, whereas its per-task metric
file says 84.2167; this release uses the per-task record as its reference.
Full-class CUB uses ten tasks of 20 classes. The unrelated `20-10` experiment
only covers 110 classes in ten tasks and is excluded.

See [third-party notices](THIRD_PARTY_NOTICES.md) for the upstream CLIP/LoRA components.
