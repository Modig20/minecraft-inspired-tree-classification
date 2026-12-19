import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_macro_metrics_from_confusion(confusion_dict):
    """Derive exact macro precision, recall, and F1 from per-group 2x2 confusion matrices."""
    precisions, recalls, f1s = [], [], []
    for matrix in confusion_dict.values():
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


def infer_device_label(model_name, weights_dir):
    meta_map = {
        "Custom CNN": "custom_cnn_metadata.json",
        "MobileNetV3-Small": "mobilenet_metadata.json",
    }
    filename = meta_map.get(model_name)
    if filename:
        meta_path = weights_dir / filename
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            dev = str(meta.get("device", "cpu")).lower()
            return "GPU" if "cuda" in dev or "gpu" in dev else "CPU"
    return "CPU"


def plot_training_curves(metadata_path, output_path, title_prefix):
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    history = metadata.get("history")
    if not history or not history.get("train_loss"):
        return None

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    train_acc = [v * 100.0 for v in history["train_accuracy"]]
    val_acc = [v * 100.0 for v in history["val_accuracy"]]
    best_epoch = metadata.get("best_epoch") or int(np.argmin(val_loss) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Validation Loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title(f"{title_prefix}: Loss vs. Epoch")
    axes[0].set_xlabel("Epoch (count)")
    axes[0].set_ylabel("BCEWithLogits Loss (unitless)")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Train Exact-Match Acc")
    axes[1].plot(epochs, val_acc, marker="s", label="Validation Exact-Match Acc")
    axes[1].axvline(best_epoch, color="gray", linestyle="--", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title(f"{title_prefix}: Exact-Match Accuracy vs. Epoch")
    axes[1].set_xlabel("Epoch (count)")
    axes[1].set_ylabel("Exact-Match Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate(results_dir, weights_dir="weights"):
    results_dir = Path(results_dir)
    weights_dir = Path(weights_dir)
    source = results_dir / "evaluation_results.json"
    if not source.exists():
        raise FileNotFoundError("Evaluation results missing. Run evaluate_models.py first.")
    data = json.loads(source.read_text(encoding="utf-8"))
    confusion_matrices = data.get("confusion_matrices", {})

    enriched_rows = []
    for row in data["models"]:
        item = dict(row)
        model_name = item["model"]
        if "macro_f1" not in item or item["macro_f1"] is None:
            if model_name in confusion_matrices:
                mp, mr, mf1 = compute_macro_metrics_from_confusion(confusion_matrices[model_name])
                item["macro_precision"] = mp
                item["macro_recall"] = mr
                item["macro_f1"] = mf1
        item["device"] = item.get("device") or infer_device_label(model_name, weights_dir)
        item["prediction_time_per_image_ms"] = (
            float(item["prediction_time_per_image_seconds"]) * 1000.0
            if item.get("prediction_time_per_image_seconds") is not None
            else None
        )
        raw_params = item.get("parameter_count")
        item["parameter_count_millions"] = (
            0.0 if raw_params is None or pd.isna(raw_params) else round(float(raw_params) / 1_000_000.0, 4)
        )
        item["training_time_minutes"] = round(float(item["training_time_seconds"]) / 60.0, 2)
        enriched_rows.append(item)

    table = pd.DataFrame(enriched_rows)
    table.to_csv(results_dir / "model_comparison.csv", index=False)

    # Create a clean rubric-aligned markdown summary table
    slot_map = {
        "HOG + KNN": "A. Classical",
        "Custom CNN": "B. From scratch",
        "MobileNetV3-Small": "C. Pretrained",
    }
    summary_table = pd.DataFrame({
        "Method": table["model"],
        "Slot": [slot_map.get(m, "") for m in table["model"]],
        "Exact-Match Acc (%)": (table["accuracy"] * 100.0).round(2),
        "Macro F1 (%)": (table["macro_f1"] * 100.0).round(2),
        "Weighted F1 (%)": (table["f1_score"] * 100.0).round(2),
        "Runtime (ms/img)": table["prediction_time_per_image_ms"].round(2),
        "Device": table["device"],
        "Params (M)": table["parameter_count_millions"].round(2),
        "Train Time (min)": table["training_time_minutes"].round(2),
    })
    with (results_dir / "model_comparison.md").open("w", encoding="utf-8") as handle:
        handle.write(summary_table.to_markdown(index=False))

    # 1. Exact-Match Accuracy comparison (%)
    fig, ax = plt.subplots(figsize=(8, 5))
    acc_pct = table["accuracy"] * 100.0
    bars = ax.bar(table["model"], acc_pct, color=["#4C78A8", "#F58518", "#54A24B"][:len(table)])
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 100)
    ax.set_title("Test Exact-Match Accuracy Comparison (N=364)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, acc_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(results_dir / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Classification metrics comparison (%) including Macro F1
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.18
    metric_specs = [
        ("accuracy", "Exact-Match Acc"),
        ("macro_f1", "Macro F1"),
        ("f1_score", "Weighted F1"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
    ]
    for offset, (column, label) in enumerate(metric_specs):
        if column in table:
            ax.bar(
                [i + offset * width for i in range(len(table))],
                table[column] * 100.0,
                width=width,
                label=label,
            )
    ax.set_xticks([i + width * 2.0 for i in range(len(table))], table["model"], rotation=15, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=2)
    ax.set_title("Classification Quality Metrics Comparison (Test Set)")
    fig.tight_layout()
    fig.savefig(results_dir / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Inference runtime comparison (ms/image with device noted)
    if "prediction_time_per_image_ms" in table:
        device_note = "/".join(sorted(set(table["device"].astype(str))))
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(
            table["model"],
            table["prediction_time_per_image_ms"],
            color=["#4C78A8", "#F58518", "#54A24B"][:len(table)],
        )
        ax.set_ylabel(f"Inference Runtime (ms / image, {device_note})")
        ax.set_xlabel("Model")
        ax.set_title(f"Prediction Speed Comparison ({device_note})")
        ax.set_ylim(0, float(table["prediction_time_per_image_ms"].max()) * 1.18)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        for bar, val in zip(bars, table["prediction_time_per_image_ms"]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.2f} ms", ha="center", va="bottom", fontsize=9)
        plt.xticks(rotation=15, ha="right")
        fig.tight_layout()
        fig.savefig(results_dir / "prediction_speed_comparison.png", dpi=150)
        plt.close(fig)

    # 4. Training & Validation Curves from saved metadata JSONs
    plot_training_curves(
        weights_dir / "custom_cnn_metadata.json",
        results_dir / "training_curves_custom_cnn.png",
        "Custom CNN (From Scratch)",
    )
    plot_training_curves(
        weights_dir / "mobilenet_metadata.json",
        results_dir / "training_curves_mobilenet.png",
        "MobileNetV3-Small (Pretrained)",
    )

    print(summary_table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--weights-dir", default="weights")
    args = parser.parse_args()
    generate(args.results_dir, args.weights_dir)


if __name__ == "__main__":
    main()
