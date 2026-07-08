"""Generate the three benchmark plots from experiments/results.csv.

Produces (into experiments/plots/ by default):
    * accuracy_vs_rounds.png        - global test accuracy vs communication round
    * loss_vs_rounds.png            - global test loss vs communication round
    * final_accuracy_comparison.png - final-round accuracy per algorithm (bar)

Usage:
    python src/visualization/plot_results.py
    python src/visualization/plot_results.py --results experiments/results.csv --out-dir experiments/plots
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / CPU-friendly backend
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_like: str) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (REPO_ROOT / p)


def plot_accuracy_vs_rounds(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    for algo, group in df.groupby("algorithm"):
        group = group.sort_values("round")
        plt.plot(group["round"], group["global_acc"], marker="o", label=algo.upper())
    plt.xlabel("Communication round")
    plt.ylabel("Global test accuracy")
    plt.title("Accuracy vs Communication Rounds")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_vs_rounds.png", dpi=150)
    plt.close()


def plot_loss_vs_rounds(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    for algo, group in df.groupby("algorithm"):
        group = group.sort_values("round")
        plt.plot(group["round"], group["global_loss"], marker="o", label=algo.upper())
    plt.xlabel("Communication round")
    plt.ylabel("Global test loss")
    plt.title("Loss vs Communication Rounds")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_vs_rounds.png", dpi=150)
    plt.close()


def plot_final_accuracy_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    # Final-round row per algorithm.
    finals = df.sort_values("round").groupby("algorithm", as_index=False).tail(1)
    finals = finals.sort_values("algorithm")

    labels = [a.upper() for a in finals["algorithm"]]
    accs = finals["global_acc"].tolist()
    has_std = "std_client_acc" in finals.columns
    stds = finals["std_client_acc"].tolist() if has_std else None

    plt.figure(figsize=(6, 5))
    bars = plt.bar(labels, accs, yerr=stds, capsize=6, color=["#4C72B0", "#DD8452", "#55A868"][: len(labels)])
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{acc:.3f}",
                 ha="center", va="bottom")
    plt.ylabel("Final global test accuracy")
    ylabel_note = " (error bar = std across clients)" if has_std else ""
    plt.title("Final Accuracy Comparison" + ylabel_note)
    plt.ylim(0, 1)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "final_accuracy_comparison.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot FedAvg vs FedBN results.")
    parser.add_argument("--results", default="experiments/results.csv", help="Path to results.csv.")
    parser.add_argument("--out-dir", default="experiments/plots", help="Directory to write plots to.")
    args = parser.parse_args()

    results_path = resolve_path(args.results)
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    if df.empty:
        raise SystemExit(f"No rows found in {results_path}. Run an experiment first.")

    plot_accuracy_vs_rounds(df, out_dir)
    plot_loss_vs_rounds(df, out_dir)
    plot_final_accuracy_comparison(df, out_dir)

    print(f"Saved plots to: {out_dir}")
    for name in ["accuracy_vs_rounds.png", "loss_vs_rounds.png", "final_accuracy_comparison.png"]:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
