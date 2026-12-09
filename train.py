"""Run one fixed DuLBE experiment from its JSON configuration."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent


def load_config(path):
    with Path(path).open() as handle:
        config = json.load(handle)
    protocol = config["protocol"]
    options = dict(config["options"])
    options.setdefault("bridge_prior_update", "freeze")
    if options["bridge_prior_update"] not in ("freeze", "reestimate"):
        raise ValueError("bridge_prior_update must be freeze or reestimate")
    order = config["class_order"]
    count = (
        protocol["initial_increment"]
        + (options["task_num"] - 1) * protocol["increment"]
    )
    if len(order) != count or len(set(order)) != count:
        raise ValueError(
            "Class order must cover the complete incremental stream exactly once."
        )
    for key, value in options.items():
        if key.startswith("bridge_") and key.endswith("_grid") and ";" in value:
            raise ValueError(
                "Release configurations must specify a single prediction setting."
            )
    options.update(
        dataset_root=config["dataset_root"],
        class_order=order,
        model_name=config["model_path"],
        prediction_head=config["prediction"]["head"],
        prediction_key=config["prediction"]["key"],
        outdir=str(ROOT / "outputs" / Path(path).stem),
        device="cuda",
    )
    return config, SimpleNamespace(**options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="One of configs/{a,b}_*.json")
    parser.add_argument(
        "--data-root", help="Overrides the blank dataset_root in the JSON"
    )
    parser.add_argument("--weights", help="Optional local CLIP/OpenCLIP state dict")
    parser.add_argument(
        "--output", help="Output directory (default: outputs/<config name>)"
    )
    parser.add_argument("--gpu", default="0", help="CUDA device index")
    parser.add_argument(
        "--bridge-prior-update", choices=("freeze", "reestimate"),
        help="Keep old-class bridge priors fixed (default) or reestimate them each task",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate and display the configuration"
    )
    cli = parser.parse_args()
    config, args = load_config(cli.config)
    if cli.bridge_prior_update:
        args.bridge_prior_update = cli.bridge_prior_update
    if cli.data_root:
        args.dataset_root = str(Path(cli.data_root).expanduser().resolve())
    if cli.weights:
        args.model_name = str(Path(cli.weights).expanduser().resolve())
    if cli.output:
        args.outdir = str(Path(cli.output).expanduser().resolve())
    if cli.dry_run:
        print(
            json.dumps(
                {
                    "protocol": config["protocol"],
                    "options": vars(args),
                },
                indent=2,
            )
        )
        return
    if not args.dataset_root:
        parser.error("Set dataset_root in the JSON or pass --data-root /path/to/data.")
    if not Path(args.dataset_root).is_dir():
        parser.error("Dataset directory does not exist: " + args.dataset_root)
    if Path(args.outdir, "metric.jsonl").exists():
        parser.error(
            "Output already contains results; choose a new --output directory."
        )
    if args.model_name and not Path(args.model_name).is_file():
        parser.error("Checkpoint file does not exist: " + args.model_name)
    os.environ["CUDA_VISIBLE_DEVICES"] = cli.gpu
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if config["backbone"] == "openclip" and not args.model_name:
        # Export plain OpenCLIP weights before the engine resets the random seed.
        import open_clip
        import torch

        cache = Path.home() / ".cache" / "dulbe" / "vit_b16_laion400m_e32.pt"
        if not cache.is_file():
            cache.parent.mkdir(parents=True, exist_ok=True)
            model = open_clip.create_model(
                "ViT-B-16", pretrained="laion400m_e32", device="cpu"
            )
            torch.save(model.state_dict(), cache)
            del model
        args.model_name = str(cache)
    from dulbe.engine import run

    run(args, config["protocol"])


if __name__ == "__main__":
    main()
