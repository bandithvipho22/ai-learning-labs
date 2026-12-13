"""Lab 6.5: build, inspect and train the handbook SmallCNN.

The script prints every block shape, trains with augmentation, runs the 16-image
sanity check, visualises the first-layer filters and feature maps, and keeps the
best checkpoint plus ``run_summary.json``.

Fast synthetic version::

    python labs/lab_6_5_build_train_cnn/train_smallcnn.py --smoke

The default run uses CIFAR-10 (downloaded once) and the LAB 6.5 hyperparameters.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from cnnlab import engine, viz  # noqa: E402
from cnnlab.config import load_config, smoke_override, with_overrides  # noqa: E402
from cnnlab.data import build_datasets, make_loader  # noqa: E402
from cnnlab.models import build_model, count_parameters, format_parameter_table  # noqa: E402
from cnnlab.train import run_training  # noqa: E402
from labkit import set_seed  # noqa: E402
from labkit.plotting import save_figure, set_style  # noqa: E402


def print_shapes(config, bundle) -> None:
    """Print the tensor shape after each convolution block."""
    model = build_model(config.model, bundle.num_classes, config.data.image_size)
    loader = make_loader(bundle.train, 4, shuffle=False, num_workers=0, seed=42)
    images, _ = next(iter(loader))
    shapes = model.feature_shapes(images)
    print("\n== Shape after every block ==")
    for name, shape in shapes.items():
        print(f"  {name:<8} {shape}")
    print("\n" + format_parameter_table(model))


def overfit_sixteen(config, bundle, epochs: int, output_dir: Path) -> Path:
    """Memorise 16 images as a pipeline sanity check."""
    print("\n== 16-image sanity check ==")
    indices = list(range(min(16, len(bundle.train))))
    subset = Subset(bundle.train, indices)
    loader = DataLoader(subset, batch_size=len(indices), shuffle=False)
    model = build_model(config.model, bundle.num_classes, config.data.image_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses: list[float] = []
    first = last = 0.0
    for epoch in range(1, epochs + 1):
        metrics = engine.train_one_epoch(
            model, loader, criterion, optimizer, torch.device("cpu"), use_amp=False
        )
        losses.append(metrics.loss)
        if epoch == 1:
            first = metrics.loss
        last = metrics.loss
        if epoch in (1, epochs) or epoch % 10 == 0:
            print(f"  epoch {epoch:2d}: loss {metrics.loss:.4f} accuracy {metrics.accuracy:.3f}")
    print(f"  loss {first:.4f} -> {last:.4f}. A working pipeline can memorise 16 images.")
    set_style()
    fig, axis = plt.subplots(figsize=(6, 3.4))
    axis.plot(range(1, len(losses) + 1), losses, marker="o", color="#c55a11")
    axis.set_xlabel("epoch")
    axis.set_ylabel("loss on the 16 images")
    axis.set_title("Sanity check: can the model memorise 16 images?")
    return save_figure(fig, output_dir / "overfit_16_images.png")


def inspect_filters(config, bundle, checkpoint: Path, output_dir: Path) -> tuple[Path, Path]:
    """Reload the best checkpoint and visualise filters and feature maps."""
    model = build_model(config.model, bundle.num_classes, config.data.image_size)
    engine.load_checkpoint(checkpoint, model)
    model.eval()
    filters = viz.plot_filters(model, output_dir / "first_layer_filters.png")
    image, _ = bundle.test[0]
    maps = viz.plot_feature_maps(model, image, output_dir / "feature_maps.png")
    return filters, maps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and train the handbook SmallCNN")
    parser.add_argument(
        "--config",
        default=str(MODULE_ROOT / "configs" / "small_cnn.yaml"),
        help="experiment YAML",
    )
    parser.add_argument("--smoke", action="store_true", help="synthetic CPU run")
    parser.add_argument("--device", default=None, help="cpu, cuda or auto")
    parser.add_argument("--epochs", type=int, default=None, help="override epochs")
    parser.add_argument("--overfit-epochs", type=int, default=None, help="16-image epochs")
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_5"),
        help="artefact folder",
    )
    args = parser.parse_args(argv)
    set_seed(42)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    if args.smoke:
        config = smoke_override(config)
    config = with_overrides(
        config,
        epochs=args.epochs,
        run_name="lab_6_5_smoke" if args.smoke else "lab_6_5",
        output_dir=str(output_dir),
    )
    bundle = build_datasets(config.data, config.model.name, config.model.pretrained)
    print_shapes(config, bundle)
    print(
        f"\nAugmentation: {'on' if config.data.augment else 'off'} | "
        f"image size {config.data.image_size} | device {args.device or 'auto'}"
    )

    result = run_training(config, device=args.device)
    run_dir = Path(result["run_dir"])
    filters, feature_maps = inspect_filters(config, bundle, run_dir / "best.pt", output_dir)
    overfit_epochs = args.overfit_epochs or (40 if args.smoke else 60)
    overfit_figure = overfit_sixteen(config, bundle, overfit_epochs, output_dir)

    print("\n== Artefacts ==")
    print(f"  run summary      : {result['summary_path']}")
    print(f"  best checkpoint  : {run_dir / 'best.pt'}")
    print(f"  learning curves  : {run_dir / 'learning_curves.png'}")
    print(f"  confusion matrix : {run_dir / 'confusion_matrix.png'}")
    print(f"  first filters    : {filters}")
    print(f"  feature maps     : {feature_maps}")
    print(f"  overfit check    : {overfit_figure}")
    print(
        f"  parameters       : {count_parameters(build_model(config.model, bundle.num_classes, config.data.image_size)):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
