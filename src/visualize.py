import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import CLASS_ORDER, FIGURES_DIR, RANDOM_SEED, RESULTS_DIR

PALETTE = {"Healthy": "#2563eb", "Outer Race": "#d97706", "Inner Race": "#dc2626", "Mixed Fault": "#7c3aed"}


def generate_all_plots(
    features_csv: str | Path,
    results_dir: str | Path = RESULTS_DIR,
    figures_dir: str | Path = FIGURES_DIR,
) -> list[Path]:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    res_path = Path(results_dir)
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    saved = []

    df = pd.read_csv(features_csv)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns]
    present_classes = [c for c in CLASS_ORDER if c in df["Fault_Class"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    sns.boxplot(data=df, x="Fault_Class", y="Vib_Kurtosis", order=present_classes, palette=PALETTE, ax=axes[0])
    axes[0].set_title("(a) Housing Vibration Kurtosis by Fault Class", fontweight="bold")
    axes[0].set_xlabel("Motor Health Class")
    axes[0].set_ylabel("Vibration Kurtosis")

    vc = df["Fault_Class"].value_counts().reindex(present_classes)
    axes[1].bar(vc.index, vc.values, color=[PALETTE[c] for c in vc.index], edgecolor="#1e293b")
    axes[1].set_title(f"(b) Class Distribution (N = {len(df):,} Windows)", fontweight="bold")
    axes[1].set_xlabel("Motor Health Class")
    axes[1].set_ylabel("Window Count")
    plt.tight_layout()
    p = fig_path / "fig2_eda_distributions.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    saved.append(p)

    fig, ax = plt.subplots(figsize=(9.5, 7.6))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Pearson Correlation Matrix Across Engineered Features", fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    p = fig_path / "fig3_correlation_heatmap.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    saved.append(p)

    X_sc = StandardScaler().fit_transform(df[num_cols])
    pca = PCA(n_components=3, random_state=RANDOM_SEED)
    pcs = pca.fit_transform(X_sc)
    var_exp = pca.explained_variance_ratio_ * 100

    fig = plt.figure(figsize=(9.2, 6.8))
    ax = fig.add_subplot(111, projection="3d")
    for cls in present_classes:
        mask = (df["Fault_Class"] == cls).values
        ax.scatter(pcs[mask, 0], pcs[mask, 1], pcs[mask, 2], label=cls, color=PALETTE[cls], alpha=0.6, s=16)
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% Var)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% Var)")
    ax.set_zlabel(f"PC3 ({var_exp[2]:.1f}% Var)")
    ax.set_title("3D PCA Scatter Plot of Standardized Motor Telemetry", fontweight="bold")
    ax.legend(title="Fault Class")
    plt.tight_layout()
    p = fig_path / "fig4_pca_3d_scatter.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    saved.append(p)

    with open(res_path / "evaluation_artifacts.json") as f:
        artifacts = json.load(f)
    metrics_df = pd.read_csv(res_path / "model_metrics.csv")
    class_names = artifacts["class_names"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2))
    for ax, (_, row) in zip(axes.flat, metrics_df.iterrows()):
        name = row["Model"]
        cm = np.array(artifacts["confusion_matrices"][name])
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
        annot = np.array([[f"{cm[i,j]}\n({cm_pct[i,j]:.1f}%)" for j in range(len(class_names))] for i in range(len(class_names))])
        sns.heatmap(cm_pct, annot=annot, fmt="", cmap="YlGnBu", vmin=0, vmax=100,
                    xticklabels=class_names, yticklabels=class_names, cbar=False, ax=ax)
        ax.set_title(f"{name}\nTest Acc: {row['Test_Acc']:.1f}% | Mixed F1: {row['Mixed_F1']:.3f}", fontweight="bold")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
    plt.tight_layout()
    p = fig_path / "fig5_confusion_matrices.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    saved.append(p)

    rfe_df = pd.read_csv(res_path / "rfe_tradeoff.csv")
    fig, ax1 = plt.subplots(figsize=(9.2, 4.8))
    l1 = ax1.plot(rfe_df["k"], rfe_df["Macro_F1"], marker="o", lw=2.2, color="#0f766e", label="Macro F1")
    l2 = ax1.plot(rfe_df["k"], rfe_df["Mixed_F1"], marker="s", lw=2.2, color="#dc2626", label="Mixed Fault F1")
    ax1.set_xlabel("Number of Retained Features (k)")
    ax1.set_ylabel("F1-Score")
    ax2 = ax1.twinx()
    l3 = ax2.plot(rfe_df["k"], rfe_df["Latency_ms"], marker="^", lw=2.0, linestyle=":", color="#2563eb", label="Latency (ms)")
    ax2.set_ylabel("Inference Latency (ms)", color="#2563eb")
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right")
    ax1.set_title("RFE Pareto Trade-Off: Classification F1 vs. Inference Latency", fontweight="bold")
    plt.tight_layout()
    p = fig_path / "fig6_rfe_tradeoff.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    saved.append(p)

    imp_df = pd.read_csv(res_path / "feature_importance.csv").iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    axes[0].barh(imp_df["Feature"], imp_df["Gain_Importance_Pct"], color="#0f766e", edgecolor="#0f172a")
    axes[0].set_title("(a) XGBoost Gain Importance (%)", fontweight="bold")
    axes[0].set_xlabel("Normalized Gain (%)")

    axes[1].barh(imp_df["Feature"], imp_df["Perm_Importance_Mean"], xerr=imp_df["Perm_Importance_Std"],
                 color="#2563eb", edgecolor="#0f172a", capsize=4)
    axes[1].set_title("(b) Permutation Feature Importance (Macro F1 Drop)", fontweight="bold")
    axes[1].set_xlabel("Mean Decrease in Macro F1")
    plt.tight_layout()
    p = fig_path / "fig7_permutation_importance.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    saved.append(p)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    x = np.arange(len(metrics_df))
    w = 0.35
    axes[0].bar(x - w/2, metrics_df["Test_Acc"], w, label="Test Accuracy (%)", color="#0f766e")
    axes[0].bar(x + w/2, metrics_df["Mixed_F1"] * 100, w, label="Mixed Fault F1 (%)", color="#d97706")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_df["Model"], rotation=15, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("(a) Accuracy & Mixed Fault F1", fontweight="bold")
    axes[0].legend()

    axes[1].bar(metrics_df["Model"], metrics_df["Latency_ms"], color=["#dc2626", "#f59e0b", "#2563eb", "#0f766e"])
    axes[1].set_ylabel("Single-Sample Latency (ms)")
    axes[1].set_title("(b) Embedded Inference Latency", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=15, labelsize=8.5)
    plt.tight_layout()
    p = fig_path / "fig8_model_benchmark_latency.png"
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    saved.append(p)

    return saved
