<p align="center">
  <img src="assets/logo.png" alt="DuLBE" width="240">
</p>

<h2 align="center">AAAI 2027</h2>

## Dual-Mode Low-Rank Learner with Bridge-Prototype Ensemble for Vision-Language Class-Incremental Learning

<p align="center">
  <img src="assets/overview.png" alt="Overview of DuLBE" width="720">
</p>

DuLBE performs exemplar-free class-incremental learning with CLIP through
gradient-guided dual-mode low-rank adaptation. A compact shared mode reuses
historically occupied visual directions, while low-interference residual modes
learn task-specific knowledge. Classification gradients update both modes,
whereas distillation protects semantic structure only in the shared mode.
At inference, reliability-weighted prototypes along visual-text geodesic bridges
combine complementary visual and textual decision structures.

[Paper](https://arxiv.org/abs/2609.36759)

## Installation

Use Python 3.8.20, PyTorch 2.4.1, torchvision 0.19.1,
CUDA 12.1, and OpenCLIP 1.3.0.

```bash
conda create -n dulbe python=3.8 -y
conda activate dulbe
pip install -r requirements.txt
```

### Pretrained weights

The experiments use the following pretrained backbones:

| Setting | Backbone | Pretraining | Official weight download |
| --- | --- | --- | --- |
| A | OpenAI CLIP ViT-B/16 | OpenAI | [ViT-B-16.pt](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) |
| B | OpenCLIP ViT-B/16 | LAION-400M, `laion400m_e32` | [vit_b_16-laion400m_e32-55e67d44.pt](https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_16-laion400m_e32-55e67d44.pt) |

These are the upstream checkpoints registered by
[OpenAI CLIP](https://github.com/openai/CLIP/blob/dcba3cb2e2827b402d2701e7e1c7d9fed8a20ef1/clip/clip.py)
and [OpenCLIP 1.3.0](https://github.com/mlfoundations/open_clip/blob/v1.3.0/src/open_clip/pretrained.py).
Weights download automatically when `--weights` is omitted. Setting-B weights
are exported to `~/.cache/dulbe/vit_b16_laion400m_e32.pt` on first use.

For a manual download, pass the OpenAI checkpoint directly:

```bash
python train.py --config configs/a_cifar100.json --data-root /path/to/cifar100 --weights /path/to/ViT-B-16.pt --gpu 0
```

For OpenCLIP, first export the downloaded checkpoint as a plain state dict using
the same conversion as the automatic loader:

```python
import open_clip
import torch

model = open_clip.create_model(
    "ViT-B-16",
    pretrained="/path/to/vit_b_16-laion400m_e32-55e67d44.pt",
    device="cpu",
)
torch.save(model.state_dict(), "vit_b16_laion400m_e32_state_dict.pt")
```

```bash
python train.py --config configs/b_cifar100.json --data-root /path/to/cifar100 --weights ./vit_b16_laion400m_e32_state_dict.pt --gpu 0
```

## Datasets

Download data separately:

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

See [third-party notices](THIRD_PARTY_NOTICES.md) for the upstream CLIP/LoRA components.

## Acknowledgements

Our implementation is built upon the official repositories of
[ENGINE](https://github.com/LAMDA-CL/ICCV25-ENGINE),
[RAPF](https://github.com/linlany/RAPF),
[MG-CLIP](https://github.com/linlany/MindtheGap), and
[C3Box](https://github.com/LAMDA-CL/C3Box).
We thank the authors for sharing their code.

## License

DuLBE's original contributions are released under the [MIT License](LICENSE).
Third-party code retains its respective rights and licensing terms; see
[third-party notices](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{he2026dulbe,
  title={Dual-Mode Low-Rank Learner with Bridge-Prototype Ensemble for Vision-Language Class-Incremental Learning},
  author={He, Chiyuan and Qiu, Zihuan and Meng, Fanman and Wang, Chao and Chen, Liangjiang and Xu, Linfeng and Wu, Qingbo and Li, Hongliang},
  journal={arXiv preprint arXiv:2609.36759},
  year={2026},
  url={https://arxiv.org/abs/2609.36759}
}
```
