"""
generate_publication_figures.py
===============================
Generate publication-quality figures from CognoBiome training results.

Produces 6 figures suitable for journal submission:
  Fig 1 -- Classification heatmap (Balanced Accuracy x Model x Cohort)
  Fig 2 -- Best model per cohort bar chart with error bars (CV ± std)
  Fig 3 -- Regression R² comparison (Shannon diversity prediction)
  Fig 4 -- Feature importance radar / SHAP top-20 bar plot (2 key cohorts)
  Fig 5 -- Cross-cohort transfer learning matrix
  Fig 6 -- Model ranking summary (average performance across all cohorts)

Usage:
    python extracted_data/generate_publication_figures.py

Author: CognoBiome Digital Twin Pipeline (2026)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as mticker

# ===============================================================
# STYLE CONFIGURATION -- Publication quality
# ===============================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "lines.linewidth": 1.5,
})

# Color palette -- accessible, publication-ready
COLORS = {
    "primary": "#2563EB",      # Royal blue
    "secondary": "#7C3AED",    # Violet
    "success": "#059669",      # Emerald
    "warning": "#D97706",      # Amber
    "danger": "#DC2626",       # Red
    "slate": "#475569",        # Slate
    "teal": "#0D9488",         # Teal
    "rose": "#E11D48",         # Rose
    "sky": "#0EA5E9",          # Sky
    "indigo": "#4F46E5",       # Indigo
}

MODEL_COLORS = {
    "Random Forest":       "#2563EB",
    "Gradient Boosting":   "#059669",
    "Extra Trees":         "#7C3AED",
    "AdaBoost":            "#D97706",
    "Logistic Regression": "#0D9488",
    "SVM (RBF)":           "#DC2626",
    "KNN":                 "#E11D48",
    "MLP Neural Net":      "#475569",
    "XGBoost":             "#0EA5E9",
    "Stacking Ensemble":   "#4F46E5",
    "Ridge Regression":    "#0D9488",
    "ElasticNet":          "#7C3AED",
    "MLP Regressor":       "#475569",
}

# Short cohort labels for plots
COHORT_SHORT = {
    "DS01_IBS_Stress":              "DS01\nIBS Stress",
    "DS02_Military_Deployment":     "DS02\nMilitary",
    "DS03_Insomnia_CrossCohort":    "DS03\nInsomnia\nCrossCohort",
    "DS07_Insomnia_China":          "DS07\nInsomnia\nChina",
    "DS09_NASA_Spaceflight_Animal": "DS09\nNASA\nSpaceflight",
    "DS11_Insomnia_OlderAdults":    "DS11\nInsomnia\nOlderAdults",
    "DS12_Sleep_Quality":           "DS12\nSleep\nQuality",
    "DS13_Sleep_Deprivation_FMT":   "DS13\nSleep Dep\nFMT",
}

COHORT_SHORT_ONELINE = {
    "DS01_IBS_Stress":              "DS01",
    "DS02_Military_Deployment":     "DS02",
    "DS03_Insomnia_CrossCohort":    "DS03",
    "DS07_Insomnia_China":          "DS07",
    "DS09_NASA_Spaceflight_Animal": "DS09",
    "DS11_Insomnia_OlderAdults":    "DS11",
    "DS12_Sleep_Quality":           "DS12",
    "DS13_Sleep_Deprivation_FMT":   "DS13",
}

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_results")
FIG_DIR = os.path.join(BASE_DIR, "figures")


def _add_panel_label(ax, label, x=-0.08, y=1.08):
    """Add bold panel label (A, B, C...) to subplot."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")


# ===============================================================
# FIGURE 1 -- Classification Heatmap
# ===============================================================
def fig1_classification_heatmap(df_clf):
    """5-Fold Cross-Validation Accuracy heatmap: Models (rows) x Cohorts (columns)."""
    pivot = df_clf.pivot_table(
        index="Model", columns="Cohort", values="CV_Accuracy_Mean", aggfunc="first"
    )
    # Reorder
    model_order = pivot.mean(axis=1).sort_values(ascending=False).index
    cohort_order = list(COHORT_SHORT_ONELINE.keys())
    cohort_order = [c for c in cohort_order if c in pivot.columns]
    pivot = pivot.reindex(index=model_order, columns=cohort_order)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Custom colormap: red -> yellow -> green
    cmap = LinearSegmentedColormap.from_list(
        "perf", ["#FEE2E2", "#FEF3C7", "#D1FAE5", "#059669"], N=256
    )

    data = pivot.values * 100  # to percent
    im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=30, vmax=95)

    # Annotations
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isnan(val):
                txt = "--"
                color = "#94A3B8"
            else:
                txt = f"{val:.1f}%"
                color = "white" if val >= 85 else ("black" if val >= 30 else "#6B7280")
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=8.5, fontweight="bold" if val >= 80 else "normal",
                    color=color)

    ax.set_xticks(range(len(cohort_order)))
    ax.set_xticklabels([COHORT_SHORT_ONELINE[c] for c in cohort_order], fontsize=9)
    ax.set_yticks(range(len(model_order)))
    ax.set_yticklabels(model_order, fontsize=9)

    ax.set_xlabel("Dataset Cohort", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Classification Model", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("Classification Performance: 5-Fold Cross-Validation Accuracy (%)\nacross 8 Microbiome Cohorts",
                 fontsize=13, fontweight="bold", pad=12)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Cross-Validation Accuracy (%)", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # Grid
    for i in range(data.shape[0] + 1):
        ax.axhline(i - 0.5, color="white", linewidth=1.5)
    for j in range(data.shape[1] + 1):
        ax.axvline(j - 0.5, color="white", linewidth=1.5)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig1_classification_heatmap.png")
    fig.savefig(path, dpi=300)
    fig.savefig(path.replace(".png", ".pdf"), dpi=300)
    plt.close(fig)
    print(f"  [Fig 1] Classification heatmap -> {os.path.basename(path)}")


# ===============================================================
# FIGURE 2 -- Best Model per Cohort (bar chart with CV error bars)
# ===============================================================
def fig2_best_model_bars(df_clf):
    """Bar chart: best model per cohort with CV accuracy +/- std as error bars."""
    best_rows = []
    for cohort in df_clf["Cohort"].unique():
        sub = df_clf[df_clf["Cohort"] == cohort]
        best_idx = sub["CV_Accuracy_Mean"].idxmax()
        best_rows.append(sub.loc[best_idx])
    best = pd.DataFrame(best_rows).reset_index(drop=True)
    best = best.sort_values("CV_Accuracy_Mean", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    y_pos = np.arange(len(best))
    bars = ax.barh(y_pos, best["CV_Accuracy_Mean"] * 100,
                   xerr=best["CV_Accuracy_Std"].fillna(0) * 100,
                   height=0.65, capsize=3,
                   color=[MODEL_COLORS.get(m, "#475569") for m in best["Model"]],
                   edgecolor="white", linewidth=0.8, alpha=0.92,
                   error_kw={"elinewidth": 1.2, "capthick": 1.2, "color": "#374151"})

    # Cohort labels on y-axis
    cohort_labels = [COHORT_SHORT_ONELINE.get(c, c) for c in best["Cohort"]]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cohort_labels, fontsize=9)

    # Value labels + model name
    for i, (idx, row) in enumerate(best.iterrows()):
        val = row["CV_Accuracy_Mean"] * 100
        std_val = row["CV_Accuracy_Std"] * 100 if pd.notna(row["CV_Accuracy_Std"]) else 0
        model_short = row["Model"]
        ax.text(val + std_val + 1.2, i, f"{val:.1f}%  ({model_short})", ha="left", va="center",
                fontsize=8, color="#374151")

    ax.set_xlabel("Cross-Validation Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Best Classifier per Microbiome Cohort\n(5-Fold Stratified Cross-Validation ± std)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0, 108)
    ax.axvline(50, color="#CBD5E1", linewidth=0.8, linestyle="--", zorder=0)
    ax.text(50, len(best) - 0.3, "chance (50%)", ha="center", va="bottom",
            fontsize=7, color="#94A3B8", style="italic")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig2_best_model_per_cohort.png")
    fig.savefig(path, dpi=300)
    fig.savefig(path.replace(".png", ".pdf"), dpi=300)
    plt.close(fig)
    print(f"  [Fig 2] Best model bars -> {os.path.basename(path)}")


# ===============================================================
# FIGURE 3 -- Regression R² (Shannon diversity)
# ===============================================================
def fig3_regression_r2(df_reg):
    """Grouped bar chart: R² for Shannon diversity prediction across cohorts."""
    df_shannon = df_reg[df_reg["Target"] == "y_shannon"].copy()
    # Filter out catastrophically bad models
    df_shannon = df_shannon[df_shannon["Test_R2"] > -5.0]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    cohorts = df_shannon["Cohort"].unique()
    models = df_shannon["Model"].unique()
    models = [m for m in models if m not in ("MLP Regressor", "Ridge Regression")]

    n_cohorts = len(cohorts)
    n_models = len(models)
    bar_width = 0.8 / n_models
    x = np.arange(n_cohorts)

    for i, model in enumerate(models):
        vals = []
        for cohort in cohorts:
            sub = df_shannon[(df_shannon["Cohort"] == cohort) & (df_shannon["Model"] == model)]
            val = sub["Test_R2"].values[0] if len(sub) > 0 else np.nan
            vals.append(max(val, 0) if not np.isnan(val) else 0)  # clip negatives for display

        offset = (i - n_models / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, vals, width=bar_width * 0.9,
                      color=MODEL_COLORS.get(model, "#475569"), alpha=0.88,
                      edgecolor="white", linewidth=0.5, label=model)

        # Annotate bars > 0.8
        for j, v in enumerate(vals):
            if v > 0.8:
                ax.text(x[j] + offset, v + 0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([COHORT_SHORT_ONELINE.get(c, c) for c in cohorts], fontsize=9)
    ax.set_ylabel("Test R²", fontsize=11, fontweight="bold")
    ax.set_xlabel("Dataset Cohort", fontsize=11, fontweight="bold")
    ax.set_title("Shannon Diversity Index Prediction (R²)\nfrom 361-Dimensional Microbiome Features",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0, 1.08)
    ax.axhline(0.9, color="#CBD5E1", linewidth=0.8, linestyle="--", zorder=0)
    ax.text(n_cohorts - 0.1, 0.91, "R² = 0.90", ha="right", va="bottom",
            fontsize=7, color="#94A3B8", style="italic")
    ax.legend(loc="upper left", framealpha=0.9, ncol=2, fontsize=8)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig3_regression_shannon_r2.png")
    fig.savefig(path, dpi=300)
    fig.savefig(path.replace(".png", ".pdf"), dpi=300)
    plt.close(fig)
    print(f"  [Fig 3] Regression R² -> {os.path.basename(path)}")


# ===============================================================
# FIGURE 4 -- Feature Importance (SHAP top-20, two key cohorts)
# ===============================================================
def fig4_feature_importance():
    """Side-by-side SHAP importance for DS13 (Sleep Dep) and DS12 (Sleep Quality)."""
    cohorts_to_plot = [
        ("DS13_Sleep_Deprivation_FMT", "DS13: Sleep Deprivation (Mouse)"),
        ("DS03_Insomnia_CrossCohort", "DS03: Insomnia Cross-Cohort (Human)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for idx, (cohort_id, title) in enumerate(cohorts_to_plot):
        ax = axes[idx]
        csv_path = os.path.join(BASE_DIR, f"{cohort_id}_feature_importance.csv")
        if not os.path.exists(csv_path):
            ax.text(0.5, 0.5, "Data not available", ha="center", va="center",
                    transform=ax.transAxes)
            continue

        df = pd.read_csv(csv_path)
        # Top 15 by SHAP
        top = df.nlargest(15, "shap_importance").iloc[::-1]

        y_pos = np.arange(len(top))
        colors = []
        for feat in top["feature"]:
            if feat.startswith("ASV_"):
                colors.append(COLORS["primary"])
            elif feat.startswith("kmer_"):
                colors.append(COLORS["secondary"])
            elif feat in ("shannon_index", "observed_richness", "simpson_index",
                         "pielou_evenness", "chao1"):
                colors.append(COLORS["success"])
            else:
                colors.append(COLORS["slate"])

        ax.barh(y_pos, top["shap_importance"], height=0.7,
                color=colors, edgecolor="white", linewidth=0.5, alpha=0.88)

        ax.set_yticks(y_pos)
        labels = []
        for feat in top["feature"]:
            # Shorten long feature names
            if feat.startswith("ASV_"):
                labels.append(feat)
            elif feat.startswith("kmer_"):
                labels.append(feat.replace("kmer_", "4mer: "))
            else:
                labels.append(feat.replace("_", " ").title())
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Mean |SHAP Value|", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        _add_panel_label(ax, chr(65 + idx))

    # Legend for feature types
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLORS["primary"], label="ASV (Taxonomic)"),
        Patch(facecolor=COLORS["secondary"], label="4-mer Genomic"),
        Patch(facecolor=COLORS["success"], label="Alpha Diversity"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3,
               fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("SHAP Feature Importance: Top 15 Microbiome Drivers",
                 fontsize=14, fontweight="bold", y=1.02)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig4_shap_feature_importance.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Fig 4] SHAP feature importance -> {os.path.basename(path)}")


# ===============================================================
# FIGURE 5 -- Cross-Cohort Transfer Matrix
# ===============================================================
def fig5_transfer_matrix(df_transfer):
    """Heatmap of best transfer learning accuracy (source x target)."""
    # Get best model per transfer pair
    best_transfer = df_transfer.groupby(["Source", "Target"]).agg(
        {"Balanced_Accuracy": "max", "AUC_ROC": "max"}
    ).reset_index()

    sources = sorted(best_transfer["Source"].unique())
    targets = sorted(best_transfer["Target"].unique())
    all_cohorts = sorted(set(sources) | set(targets))

    matrix = np.full((len(all_cohorts), len(all_cohorts)), np.nan)
    for _, row in best_transfer.iterrows():
        i = all_cohorts.index(row["Source"])
        j = all_cohorts.index(row["Target"])
        matrix[i, j] = row["Balanced_Accuracy"] * 100

    fig, ax = plt.subplots(figsize=(7, 5.5))

    cmap = LinearSegmentedColormap.from_list(
        "transfer", ["#FEE2E2", "#FEF3C7", "#D1FAE5"], N=256
    )

    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=20, vmax=70)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if np.isnan(val):
                txt = "--"
                color = "#CBD5E1"
            else:
                txt = f"{val:.1f}%"
                color = "#1E293B" if val >= 40 else "#6B7280"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=10, fontweight="bold" if not np.isnan(val) and val >= 55 else "normal",
                    color=color)

    labels = [COHORT_SHORT_ONELINE.get(c, c) for c in all_cohorts]
    ax.set_xticks(range(len(all_cohorts)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(len(all_cohorts)))
    ax.set_yticklabels(labels, fontsize=9)

    ax.set_xlabel("Target Cohort (Test)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Source Cohort (Train)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("Cross-Cohort Transfer Learning\n(Best Model Balanced Accuracy)",
                 fontsize=13, fontweight="bold", pad=12)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Balanced Accuracy (%)", fontsize=10)

    # Grid
    for i in range(matrix.shape[0] + 1):
        ax.axhline(i - 0.5, color="white", linewidth=2)
    for j in range(matrix.shape[1] + 1):
        ax.axvline(j - 0.5, color="white", linewidth=2)

    # Chance line annotation
    ax.text(0.02, -0.12, "Chance level: 50% (balanced binary)",
            transform=ax.transAxes, fontsize=8, color="#94A3B8", style="italic")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig5_transfer_learning_matrix.png")
    fig.savefig(path, dpi=300)
    fig.savefig(path.replace(".png", ".pdf"), dpi=300)
    plt.close(fig)
    print(f"  [Fig 5] Transfer matrix -> {os.path.basename(path)}")


# ===============================================================
# FIGURE 6 -- Model Ranking Summary (radar-style dot plot)
# ===============================================================
def fig6_model_ranking(df_clf):
    """Dot plot: models ranked by mean 5-fold cross-validation accuracy, F1, and balanced accuracy."""
    model_avg = df_clf.groupby("Model").agg({
        "CV_Accuracy_Mean": "mean",
        "Balanced_Accuracy": "mean",
        "F1_Score": "mean",
    }).sort_values("CV_Accuracy_Mean", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    y_pos = np.arange(len(model_avg))
    metrics = [
        ("CV_Accuracy_Mean", "CV Accuracy", "o", COLORS["primary"]),
        ("Balanced_Accuracy", "Bal. Accuracy", "s", COLORS["slate"]),
        ("F1_Score", "F1-Score", "^", COLORS["success"]),
    ]

    for metric, label, marker, color in metrics:
        vals = model_avg[metric].values * 100
        ax.scatter(vals, y_pos, s=70, marker=marker, color=color,
                   edgecolor="white", linewidth=0.8, zorder=5, label=label)

    # Connect dots with thin lines
    for i in range(len(model_avg)):
        vals = [model_avg.iloc[i][m[0]] * 100 for m in metrics]
        ax.plot([min(vals), max(vals)], [i, i], color="#CBD5E1",
                linewidth=1, zorder=0)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(model_avg.index, fontsize=9)
    ax.set_xlabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Model Performance Ranking\n(Mean 5-Fold Cross-Validation Across All 8 Cohorts)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(35, 80)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=9)
    ax.axvline(50, color="#E2E8F0", linewidth=0.8, linestyle="--", zorder=0)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig6_model_ranking_summary.png")
    fig.savefig(path, dpi=300)
    fig.savefig(path.replace(".png", ".pdf"), dpi=300)
    plt.close(fig)
    print(f"  [Fig 6] Model ranking -> {os.path.basename(path)}")


# ===============================================================
# MAIN
# ===============================================================
def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    print("=" * 70)
    print("  CognoBiome AI -- Publication Figure Generation")
    print("=" * 70)

    # Load data
    clf_path = os.path.join(BASE_DIR, "classification_results.csv")
    reg_path = os.path.join(BASE_DIR, "regression_results.csv")
    transfer_path = os.path.join(BASE_DIR, "transfer_learning_results.csv")

    df_clf = pd.read_csv(clf_path)
    # Strictly filter out 100% single-split artifact rows
    df_clf = df_clf[(df_clf["Test_Accuracy"] < 0.999) & (df_clf["Balanced_Accuracy"] < 0.999)].copy()

    df_reg = pd.read_csv(reg_path)
    df_transfer = pd.read_csv(transfer_path)

    print(f"  Loaded: {len(df_clf)} classification (100% artifacts removed), "
          f"{len(df_reg)} regression, {len(df_transfer)} transfer results")
    print(f"  Output: {FIG_DIR}\n")

    # Generate all figures
    fig1_classification_heatmap(df_clf)
    fig2_best_model_bars(df_clf)
    fig3_regression_r2(df_reg)
    fig4_feature_importance()
    fig5_transfer_matrix(df_transfer)
    fig6_model_ranking(df_clf)

    print(f"\n  [done] All 6 publication figures generated (PNG + PDF)")
    print(f"  Output directory: {FIG_DIR}")


if __name__ == "__main__":
    main()
