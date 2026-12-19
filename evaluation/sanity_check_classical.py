import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.classical_model import HOGKNNClassifier
from utils.preprocessing import extract_hog_features

PATTERNS = ["Vertical", "Horizontal", "Diagonal", "Crosshatch"]


def make_synthetic_pattern(pattern: str, variant: int = 0, size: int = 128) -> Image.Image:
    """Generate deterministic synthetic edge patterns with phase shift and Gaussian noise."""
    rng = np.random.default_rng(1000 + variant * 17 + PATTERNS.index(pattern))
    y, x = np.mgrid[0:size, 0:size]
    shift = (variant * 3) % 16

    if pattern == "Vertical":
        base = (((x + shift) // 8) % 2) * 200.0 + 25.0
    elif pattern == "Horizontal":
        base = (((y + shift) // 8) % 2) * 200.0 + 25.0
    elif pattern == "Diagonal":
        base = ((((x + y) + shift) // 10) % 2) * 200.0 + 25.0
    elif pattern == "Crosshatch":
        vert = ((x + shift) // 10) % 2
        horiz = ((y + shift) // 10) % 2
        base = np.where((vert == 1) | (horiz == 1), 220.0, 30.0)
    else:
        raise ValueError(f"Unsupported pattern: {pattern}")

    noisy = np.clip(base + rng.normal(0.0, 12.0, size=(size, size)), 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([noisy, noisy, noisy], axis=-1), mode="RGB")


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1_scores = []
    for col in range(y_true.shape[1]):
        tp = int(((y_true[:, col] == 1) & (y_pred[:, col] == 1)).sum())
        fp = int(((y_true[:, col] == 0) & (y_pred[:, col] == 1)).sum())
        fn = int(((y_true[:, col] == 1) & (y_pred[:, col] == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    return float(np.mean(f1_scores))


def run_sanity_check(results_dir="results", k=3, train_per_class=6, test_per_class=4):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_features, train_labels = [], []
    test_features, test_labels = [], []
    sample_images = {}
    mean_bin_responses = {}

    for class_idx, pattern in enumerate(PATTERNS):
        class_train_feats = []
        for variant in range(train_per_class):
            image = make_synthetic_pattern(pattern, variant=variant)
            feature = extract_hog_features(image)
            target = np.zeros(len(PATTERNS), dtype=np.float32)
            target[class_idx] = 1.0
            train_features.append(feature)
            train_labels.append(target)
            class_train_feats.append(feature)

        for variant in range(train_per_class, train_per_class + test_per_class):
            image = make_synthetic_pattern(pattern, variant=variant)
            if pattern not in sample_images:
                sample_images[pattern] = image
            feature = extract_hog_features(image)
            target = np.zeros(len(PATTERNS), dtype=np.float32)
            target[class_idx] = 1.0
            test_features.append(feature)
            test_labels.append(target)

        # Average gradient energy across the 9 unsigned orientation bins (0 deg to 180 deg)
        stacked = np.stack(class_train_feats).reshape(train_per_class, -1, 9)
        mean_bin_responses[pattern] = stacked.mean(axis=(0, 1))

    train_features_arr = np.stack(train_features).astype(np.float32)
    train_labels_arr = np.stack(train_labels).astype(np.float32)
    test_features_arr = np.stack(test_features).astype(np.float32)
    test_labels_arr = np.stack(test_labels).astype(np.int64)

    model = HOGKNNClassifier(k=k)
    model.fit(train_features_arr, train_labels_arr, PATTERNS)
    predictions, _ = model.predict(test_features_arr)

    exact_match_accuracy = float(np.all(predictions == test_labels_arr, axis=1).mean())
    macro_f1 = compute_macro_f1(test_labels_arr, predictions)

    # Plot synthetic samples and mean HOG bin response per orientation class
    fig, axes = plt.subplots(2, len(PATTERNS), figsize=(14, 6.5))
    bin_centers = np.arange(9) * 20 + 10
    for idx, pattern in enumerate(PATTERNS):
        axes[0, idx].imshow(sample_images[pattern])
        axes[0, idx].set_title(f"{pattern}\n(128x128 synthetic)")
        axes[0, idx].axis("off")

        axes[1, idx].bar(bin_centers, mean_bin_responses[pattern], width=16, color="#4C78A8")
        axes[1, idx].set_xlabel("Gradient orientation bin (deg)")
        if idx == 0:
            axes[1, idx].set_ylabel("Mean normalized HOG response")
        axes[1, idx].set_xticks([10, 50, 90, 130, 170])
        axes[1, idx].set_ylim(0, max(0.35, float(max(r.max() for r in mean_bin_responses.values())) * 1.15))

    fig.suptitle(
        f"Classical HOG + k-NN Sanity Check (k={k}) | "
        f"Exact-Match Acc: {exact_match_accuracy * 100:.1f}% | Macro F1: {macro_f1 * 100:.1f}% "
        f"(N={len(test_labels_arr)} synthetic test images)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    figure_path = results_dir / "classical_sanity_check.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    summary = {
        "check_name": "Synthetic Orientation Pattern Sanity Check (Pure NumPy HOG + k-NN)",
        "patterns": PATTERNS,
        "k": k,
        "train_samples": int(len(train_labels_arr)),
        "test_samples": int(len(test_labels_arr)),
        "feature_vector_length": int(model.feature_size),
        "exact_match_accuracy": exact_match_accuracy,
        "macro_f1": macro_f1,
        "passed": bool(exact_match_accuracy >= 0.95),
        "figure": str(figure_path),
    }
    json_path = results_dir / "classical_sanity_check.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise AssertionError(
            f"Classical HOG + k-NN sanity check failed (accuracy={exact_match_accuracy:.2%})."
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run synthetic sanity check for pure-NumPy HOG + k-NN.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    run_sanity_check(results_dir=args.results_dir, k=args.k)


if __name__ == "__main__":
    main()
