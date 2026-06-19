"""
Sweep over width and depth for Res-MLP (with and without trainable RMSNorm scale)
and measure the top Hessian eigenvalue of the loss per epoch.

Produces 2 PNGs:
  - hessian_trainable_scale.png   (RMSNorm with learnable scale)
  - hessian_fixed_scale.png       (RMSNorm with fixed scale = 1)

Each PNG has 2 subplots side-by-side:
  Left:  Width sweep  — x=epoch, y=top eigenvalue, curve heat ∝ width
  Right: Depth sweep  — x=epoch, y=top eigenvalue, curve heat ∝ depth

Usage:
    python run_sweep.py [--epochs 10] [--batch-size 128] [--hessian-batch-size 256]
"""

import argparse
import json
import os
from datetime import datetime

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import compute_loss_on_batch, evaluate, get_mnist_loaders, train_one_epoch
from models import ResMLP

from hessian_eigenthings import compute_hessian_eigenthings

# ──────────────────────────────────────────────────────────────────────
# Hessian top eigenvalue
# ──────────────────────────────────────────────────────────────────────


def inspect_hessian(
    model: nn.Module,
    dataset: tuple[torch.Tensor, torch.Tensor],
    method: str = "power_iter",
    k: int = 1,
) -> dict:
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*dataset),
        batch_size=dataset[0].shape[0],
        shuffle=False,
    )
    eigenvals, _ = compute_hessian_eigenthings(
        model, loader, torch.nn.MSELoss(), k, mode=method
    )
    if k > 1:
        return {
            "max_eigenval": eigenvals.max(),
            "mean_eigenval": eigenvals.mean(),
            "min_eigenval": eigenvals.min(),
        }
    else:
        return {"max_eigenval": eigenvals.max()}


# ──────────────────────────────────────────────────────────────────────

WIDTHS = [64, 128, 256, 512]
DEPTHS = [1, 2, 4, 8]


def get_hessian_batch(loader, device, hessian_batch_size):
    """Grab a fixed batch from the loader for Hessian computation."""
    images, labels = [], []
    collected = 0
    for img, lbl in loader:
        images.append(img)
        labels.append(lbl)
        collected += img.size(0)
        if collected >= hessian_batch_size:
            break
    images = torch.cat(images, dim=0)[:hessian_batch_size].to(device)
    labels = torch.cat(labels, dim=0)[:hessian_batch_size].to(device)
    return images, F.one_hot(labels, 10).float()


def run_single_config(
    width: int,
    depth: int,
    trainable_rmsnorm_scale: bool,
    device: torch.device,
    train_loader,
    test_loader,
    hessian_images: torch.Tensor,
    hessian_labels: torch.Tensor,
    epochs: int,
    lr: float,
) -> dict:
    """Train a single model config and record Hessian top eigenvalue per epoch."""

    model = ResMLP(
        width=width, depth=depth, trainable_rmsnorm_scale=trainable_rmsnorm_scale
    ).to(device)
    print(f"  {model}")

    hessian_data = (hessian_images, hessian_labels)

    # ── Hessian eigenvalue at INIT (epoch 0) ──
    model.eval()
    top_eig_init = inspect_hessian(model, hessian_data)["max_eigenval"]
    if hasattr(top_eig_init, "item"):
        top_eig_init = top_eig_init.item()
    print(f"    Top eigenvalue (init): {top_eig_init:.6f}")

    egvals = [top_eig_init]

    # ── Train ──
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        model.eval()
        test_loss, test_acc = evaluate(model, test_loader, device)
        print(
            f"    Epoch {epoch}/{epochs}  "
            f"train_loss={train_loss:.4f}  test_loss={test_loss:.4f}  test_acc={test_acc:.4f}"
        )

        top_eig_t = inspect_hessian(model, hessian_data)["max_eigenval"]
        if hasattr(top_eig_t, "item"):
            top_eig_t = top_eig_t.item()
        egvals.append(top_eig_t)

    return {
        "width": width,
        "depth": depth,
        "trainable_rmsnorm_scale": trainable_rmsnorm_scale,
        "num_params": sum(p.numel() for p in model.parameters()),
        "final_train_loss": train_loss,
        "final_test_loss": test_loss,
        "final_test_acc": test_acc,
        "hessian_eigenvals": egvals,  # length = epochs + 1 (init + per epoch)
    }


# ──────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────


def plot_results(
    results: list[dict], output_dir: str, fixed_depth: int, fixed_width: int
):
    """
    Produce 2 PNGs (trainable scale vs fixed scale).
    Each has 2 subplots: width sweep (left) and depth sweep (right).
    Curve color heat corresponds to the swept variable.
    """
    # Split results by trainable vs fixed scale
    trainable_results = [r for r in results if r["trainable_rmsnorm_scale"]]
    fixed_results = [r for r in results if not r["trainable_rmsnorm_scale"]]

    for label, subset in [
        ("trainable_scale", trainable_results),
        ("fixed_scale", fixed_results),
    ]:
        width_runs = [r for r in subset if r["sweep"] == "width"]
        depth_runs = [r for r in subset if r["sweep"] == "depth"]

        fig, (ax_w, ax_d) = plt.subplots(1, 2, figsize=(14, 5.5))

        # ── Width subplot ──
        if width_runs:
            widths_present = sorted(set(r["width"] for r in width_runs))
            cmap = plt.cm.viridis
            norm = mcolors.LogNorm(vmin=min(widths_present), vmax=max(widths_present))

            for r in sorted(width_runs, key=lambda r: r["width"]):
                color = cmap(norm(r["width"]))
                epochs_axis = list(range(len(r["hessian_eigenvals"])))
                ax_w.plot(
                    epochs_axis,
                    r["hessian_eigenvals"],
                    color=color,
                    linewidth=2,
                    marker="o",
                    markersize=4,
                    label=f"w={r['width']}",
                )

            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax_w, pad=0.02)
            cbar.set_label("Width", fontsize=11)

            ax_w.set_xlabel("Epoch", fontsize=12)
            ax_w.set_ylabel("Top Hessian Eigenvalue", fontsize=12)
            ax_w.set_title(f"Width Sweep (depth={fixed_depth})", fontsize=13)
            ax_w.legend(fontsize=9, loc="best")
            ax_w.grid(True, alpha=0.3)

        # ── Depth subplot ──
        if depth_runs:
            depths_present = sorted(set(r["depth"] for r in depth_runs))
            cmap = plt.cm.viridis
            norm = mcolors.LogNorm(vmin=min(depths_present), vmax=max(depths_present))

            for r in sorted(depth_runs, key=lambda r: r["depth"]):
                color = cmap(norm(r["depth"]))
                epochs_axis = list(range(len(r["hessian_eigenvals"])))
                ax_d.plot(
                    epochs_axis,
                    r["hessian_eigenvals"],
                    color=color,
                    linewidth=2,
                    marker="o",
                    markersize=4,
                    label=f"d={r['depth']}",
                )

            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax_d, pad=0.02)
            cbar.set_label("Depth", fontsize=11)

            ax_d.set_xlabel("Epoch", fontsize=12)
            ax_d.set_ylabel("Top Hessian Eigenvalue", fontsize=12)
            ax_d.set_title(f"Depth Sweep (width={fixed_width})", fontsize=13)
            ax_d.legend(fontsize=9, loc="best")
            ax_d.grid(True, alpha=0.3)

        nice_label = (
            "With Trainable RMSNorm Scale"
            if label == "trainable_scale"
            else "With Fixed RMSNorm Scale"
        )
        fig.suptitle(
            f"Top Hessian Eigenvalue Evolution — {nice_label}",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()

        out_path = os.path.join(output_dir, f"hessian_{label}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_path}")


# ──────────────────────────────────────────────────────────────────────
# Sweep
# ──────────────────────────────────────────────────────────────────────


def run_sweep(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    train_loader, test_loader = get_mnist_loaders(
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        subset_size=args.train_subset,
    )

    hessian_images, hessian_labels = get_hessian_batch(
        train_loader,
        device,
        args.hessian_batch_size,
    )
    print(f"Hessian batch: {hessian_images.shape}\n")

    results = []

    # ── Width sweep (fixed depth) ──
    print("=" * 70)
    print(f"WIDTH SWEEP  (depth={args.fixed_depth})")
    print("=" * 70)
    for width in WIDTHS:
        for trainable_scale in [True, False]:
            tag = "trainable" if trainable_scale else "fixed"
            print(f"\n[width={width}, scale={tag}]")
            result = run_single_config(
                width=width,
                depth=args.fixed_depth,
                trainable_rmsnorm_scale=trainable_scale,
                device=device,
                train_loader=train_loader,
                test_loader=test_loader,
                hessian_images=hessian_images,
                hessian_labels=hessian_labels,
                epochs=args.epochs,
                lr=args.lr,
            )
            result["sweep"] = "width"
            results.append(result)

    # ── Depth sweep (fixed width) ──
    print("\n" + "=" * 70)
    print(f"DEPTH SWEEP  (width={args.fixed_width})")
    print("=" * 70)
    for depth in DEPTHS:
        for trainable_scale in [True, False]:
            tag = "trainable" if trainable_scale else "fixed"
            print(f"\n[depth={depth}, scale={tag}]")
            result = run_single_config(
                width=args.fixed_width,
                depth=depth,
                trainable_rmsnorm_scale=trainable_scale,
                device=device,
                train_loader=train_loader,
                test_loader=test_loader,
                hessian_images=hessian_images,
                hessian_labels=hessian_labels,
                epochs=args.epochs,
                lr=args.lr,
            )
            result["sweep"] = "depth"
            results.append(result)

    # ── Save results JSON ──
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.output_dir, f"sweep_results_{timestamp}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # ── Plot ──
    print("\nGenerating plots...")
    plot_results(results, args.output_dir, args.fixed_depth, args.fixed_width)

    return results


def main():
    parser = argparse.ArgumentParser(description="Hessian eigenvalue sweep for Res-MLP")
    parser.add_argument(
        "--epochs", type=int, default=10, help="Training epochs per config"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Training batch size"
    )
    parser.add_argument(
        "--hessian-batch-size",
        type=int,
        default=256,
        help="Batch size for Hessian computation",
    )
    parser.add_argument(
        "--train-subset",
        type=int,
        default=None,
        help="Use a random subset of training data (faster runs)",
    )
    parser.add_argument(
        "--data-dir", type=str, default="./data", help="CIFAR-10 cache dir"
    )
    parser.add_argument(
        "--output-dir", type=str, default="./results", help="Where to save results"
    )
    parser.add_argument(
        "--fixed-depth",
        type=int,
        default=4,
        help="Depth held constant during width sweep",
    )
    parser.add_argument(
        "--fixed-width",
        type=int,
        default=256,
        help="Width held constant during depth sweep",
    )
    args = parser.parse_args()

    run_sweep(args)


if __name__ == "__main__":
    main()
