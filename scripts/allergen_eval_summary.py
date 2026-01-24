"""Allergen safety evaluation pipeline aligned with allergen_detection_summary.

Generates multi-threshold plots plus JSON metrics for the critical allergen IDs
specified in config.CRITICAL_ALLERGEN_IDS.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from dataset import get_dataloader
from model import get_model


def load_predictions(model_path: str, split: str, device: str) -> Dict[str, np.ndarray]:
    """Run inference and return class and ingredient predictions/targets."""
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    backbone = checkpoint.get("backbone", "resnet50")
    model = get_model(backbone=backbone, pretrained=False, device=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataloader = get_dataloader(split=split, batch_size=config.BATCH_SIZE, shuffle=False)

    ingredient_preds: List[np.ndarray] = []
    ingredient_targets: List[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Eval {split}"):
            images = batch["image"].to(device)
            _, ingredient_output = model(images)
            ingredient_preds.append(torch.sigmoid(ingredient_output).cpu().numpy())
            ingredient_targets.append(batch["ingredient_labels"].cpu().numpy())

    return {
        "preds": np.vstack(ingredient_preds),
        "targets": np.vstack(ingredient_targets),
        "count": len(dataloader.dataset),
    }


def compute_confusion(preds: np.ndarray, targets: np.ndarray, threshold: float) -> Dict[str, float]:
    preds_binary = (preds >= threshold).astype(np.int32)
    tp = np.sum((preds_binary == 1) & (targets == 1))
    fp = np.sum((preds_binary == 1) & (targets == 0))
    fn = np.sum((preds_binary == 0) & (targets == 1))
    tn = np.sum((preds_binary == 0) & (targets == 0))

    total_pos = tp + fn
    total_neg = tn + fp

    tpr = tp / total_pos if total_pos > 0 else 0.0
    fnr = fn / total_pos if total_pos > 0 else 0.0
    fpr = fp / total_neg if total_neg > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "threshold": threshold,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "TPR": tpr,
        "FNR": fnr,
        "FPR": fpr,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def sweep_thresholds(preds: np.ndarray, targets: np.ndarray, thresholds: Iterable[float]) -> List[Dict[str, float]]:
    stats = []
    for thresh in thresholds:
        stats.append(compute_confusion(preds, targets, thresh))
    return stats


def plot_multi_threshold(stats: List[Dict[str, float]], output_path: str) -> None:
    thresholds = [s["threshold"] for s in stats]
    tpr = [s["TPR"] * 100 for s in stats]
    fnr = [s["FNR"] * 100 for s in stats]
    fpr = [s["FPR"] * 100 for s in stats]
    fn_counts = [s["FN"] for s in stats]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].plot(thresholds, tpr, marker="o", color="green")
    axes[0, 0].set_title("True Positive Rate (Detection Rate)")
    axes[0, 0].set_xlabel("Threshold")
    axes[0, 0].set_ylabel("TPR (%)")
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(thresholds, fnr, marker="o", color="red")
    axes[0, 1].set_title("False Negative Rate (Miss Rate)")
    axes[0, 1].set_xlabel("Threshold")
    axes[0, 1].set_ylabel("FNR (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].bar(thresholds, fn_counts, color="tomato")
    axes[1, 0].set_title("Number of Missed Allergens (False Negatives)")
    axes[1, 0].set_xlabel("Threshold")
    axes[1, 0].set_ylabel("Count")

    axes[1, 1].plot(fpr, tpr, marker="o", color="blue")
    for idx, thresh in enumerate(thresholds):
        axes[1, 1].annotate(f"t={thresh:.2f}", (fpr[idx], tpr[idx]), textcoords="offset points", xytext=(5, -5))
    axes[1, 1].set_title("Safety vs Convenience Trade-off")
    axes[1, 1].set_xlabel("FPR (%)")
    axes[1, 1].set_ylabel("TPR (%)")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("Multi-Threshold Analysis", fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_json(stats: List[Dict[str, float]], output_path: str, extra: Dict[str, float]) -> None:
    payload = {
        "thresholds": stats,
        "meta": extra,
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Allergen multi-threshold evaluation")
    parser.add_argument("--model", required=True, help="Path to checkpoint (e.g., models/best_model.pth)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--device", default="cuda", help="Device to run evaluation on")
    parser.add_argument(
        "--thresholds",
        nargs="*",
        type=float,
        default=[0.1, 0.2, 0.3, 0.4, 0.5],
        help="Threshold values to evaluate",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(config.EVALUATION_LOGS_DIR, "allergen_summary"),
        help="Directory to store plots/metrics",
    )

    args = parser.parse_args()

    Path(args.output).mkdir(parents=True, exist_ok=True)
    preds_targets = load_predictions(args.model, args.split, args.device)

    allergen_ids = sorted(config.CRITICAL_ALLERGEN_IDS.keys())
    preds = preds_targets["preds"][:, allergen_ids]
    targets = preds_targets["targets"][:, allergen_ids]

    stats = sweep_thresholds(preds, targets, args.thresholds)

    base_name = Path(args.model).stem
    plot_path = os.path.join(args.output, f"multi_threshold_{base_name}.png")
    json_path = os.path.join(args.output, f"multi_threshold_{base_name}.json")

    plot_multi_threshold(stats, plot_path)
    save_json(
        stats,
        json_path,
        extra={
            "model": args.model,
            "split": args.split,
            "num_samples": preds_targets["count"],
            "allergen_ids": allergen_ids,
        },
    )

    print(f"Saved plot to {plot_path}")
    print(f"Saved metrics to {json_path}")


if __name__ == "__main__":
    main()
