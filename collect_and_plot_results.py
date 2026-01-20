import os, sys, shutil

os.environ['SF_BACKEND'] = 'torch'
os.environ['SF_SLIDE_BACKEND'] = 'libvips'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import slideflow as sf
from slideflow.slide import qc
import pandas as pd
import fastai
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import json

import glob

from abmil_metrics import *

def calculate_metrics(data):

    data['prediction'] = np.where(data['y_pred1'] > 0.5, 1, 0)

    TP = np.sum((data['y_true'] == 1) & (data['prediction'] == 1))
    FN = np.sum((data['y_true'] == 1) & (data['prediction'] == 0))
    TN = np.sum((data['y_true'] == 0) & (data['prediction'] == 0))
    FP = np.sum((data['y_true'] == 0) & (data['prediction'] == 1))

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    f1 = f1_score(data['y_true'], data['prediction'])
    auprc = average_precision_score(data['y_true'], data['y_pred1'])
    auroc = roc_auc_score(data['y_true'], data['y_pred1'])

    return {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'f1': f1,
        'auprc': auprc,
        'auroc': auroc
    }

def calculate_bootstrap_ci(data, metric_func, n_iterations=1000, confidence=0.95):
    bootstrap_metrics = []
    for _ in range(n_iterations):
        sample = data.sample(n=len(data), replace=True)
        bootstrap_metrics.append(metric_func(sample))
    mean = np.mean(bootstrap_metrics)
    ci = np.percentile(bootstrap_metrics, [(1-confidence)/2 * 100, (1+confidence)/2 * 100])
    return mean, ci


def find_internal_cv_predictions(model_dir, cur_label):
    """
    Find internal CV predictions file (from train_mil validation).

    The train_mil function saves results in a subdirectory like:
    - {model_dir}/00000-{cur_label}/predictions.parquet
    - {model_dir}/00001-{cur_label}/predictions.parquet (if 00000 already existed)

    This function searches for the pattern *-{cur_label}/predictions.parquet
    and excludes any attention_mil subdirectories.
    """
    # Search for pattern: {model_dir}/*-{cur_label}/predictions.parquet
    pattern = os.path.join(model_dir, f"*-{cur_label}", "predictions.parquet")
    matches = glob.glob(pattern)

    if matches:
        # Return the first match (should typically only be one)
        return matches[0]

    return None


def find_external_test_predictions(model_dir, cur_label):
    """
    Find external test predictions file (from evaluate_mil).

    The evaluate_mil function saves results in a new subdirectory like:
    - {model_dir}/*-{cur_label}/*-attention_mil/predictions.parquet (nested in trained model dir)
    - {model_dir}/*-attention_mil/predictions.parquet (sibling to trained model dir)

    This function searches for predictions in attention_mil directories.
    """
    # Option 1: Eval results nested inside trained model directory
    # Pattern: {model_dir}/*-{cur_label}/*-attention_mil/predictions.parquet
    nested_pattern = os.path.join(model_dir, f"*-{cur_label}", "*-attention_mil", "predictions.parquet")
    nested_matches = glob.glob(nested_pattern)
    if nested_matches:
        return nested_matches[0]

    # Option 2: Eval results as sibling to trained model directory
    # Pattern: {model_dir}/*-attention_mil/predictions.parquet
    sibling_pattern = os.path.join(model_dir, "*-attention_mil", "predictions.parquet")
    sibling_matches = glob.glob(sibling_pattern)
    if sibling_matches:
        return sibling_matches[0]

    return None


scripts_json_path = "/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/scripts.json"
with open(scripts_json_path, "r") as f:
    scripts_params = json.load(f)

project_dir = os.path.join(scripts_params["project_root_path"], scripts_params["project_name"])

all_data = []

outcomes = list(scripts_params["outcome_metadata_class_rules"].keys())
for outcome in outcomes:
    for fold in [10, 9, 8, 7, 6, 5, 4, 3, 2]:

        # Separate aggregation for internal CV and external test
        aggregated_internal_cv = pd.DataFrame()
        aggregated_external_test = pd.DataFrame()

        internal_cv_count = 0
        external_test_count = 0

        for r in range(10):      # Downsample replica
            for s in range(3):   # Split in k-fold
                cur_label = outcome + "_" + str(fold) + "_" + str(r) + "_" + str(s)
                model_dir = os.path.join(project_dir, "mil_models", cur_label)

                # Internal CV predictions (from train_mil validation)
                internal_cv_file = find_internal_cv_predictions(model_dir, cur_label)
                if internal_cv_file and os.path.exists(internal_cv_file):
                    data = pd.read_parquet(internal_cv_file)
                    aggregated_internal_cv = pd.concat([aggregated_internal_cv, data])
                    internal_cv_count += 1
                else:
                    print(f"Internal CV file not found for: {cur_label}")

                # External test predictions (from evaluate_mil)
                external_test_file = find_external_test_predictions(model_dir, cur_label)
                if external_test_file and os.path.exists(external_test_file):
                    data = pd.read_parquet(external_test_file)
                    aggregated_external_test = pd.concat([aggregated_external_test, data])
                    external_test_count += 1
                else:
                    print(f"External test file not found for: {cur_label}")

        # Process internal CV results
        if internal_cv_count > 0:
            aggregated_internal_cv['prediction'] = np.where(aggregated_internal_cv['y_pred1'] > 0.5, 1, 0)
            metrics = calculate_metrics(aggregated_internal_cv)
            bootstrapped_metrics = {}
            print(f"Bootstrapping Internal CV: {outcome}_{fold}")
            for metric_name, metric_value in metrics.items():
                mean, (ci_low, ci_high) = calculate_bootstrap_ci(
                    aggregated_internal_cv,
                    lambda x: calculate_metrics(x)[metric_name]
                )
                bootstrapped_metrics[metric_name + "_mean"] = mean
                bootstrapped_metrics[metric_name + "_ci_low"] = ci_low
                bootstrapped_metrics[metric_name + "_ci_high"] = ci_high

            bootstrapped_metrics["outcome"] = outcome
            bootstrapped_metrics["downsample"] = (fold / 10)
            bootstrapped_metrics["eval_type"] = "internal_cv"
            all_data.append(bootstrapped_metrics)
        else:
            print(f"{outcome}_{fold} did not have internal CV records")

        # Process external test results
        if external_test_count > 0:
            aggregated_external_test['prediction'] = np.where(aggregated_external_test['y_pred1'] > 0.5, 1, 0)
            metrics = calculate_metrics(aggregated_external_test)
            bootstrapped_metrics = {}
            print(f"Bootstrapping External Test: {outcome}_{fold}")
            for metric_name, metric_value in metrics.items():
                mean, (ci_low, ci_high) = calculate_bootstrap_ci(
                    aggregated_external_test,
                    lambda x: calculate_metrics(x)[metric_name]
                )
                bootstrapped_metrics[metric_name + "_mean"] = mean
                bootstrapped_metrics[metric_name + "_ci_low"] = ci_low
                bootstrapped_metrics[metric_name + "_ci_high"] = ci_high

            bootstrapped_metrics["outcome"] = outcome
            bootstrapped_metrics["downsample"] = (fold / 10)
            bootstrapped_metrics["eval_type"] = "external_test"
            all_data.append(bootstrapped_metrics)
        else:
            print(f"{outcome}_{fold} did not have external test records")

all_data_df = pd.DataFrame(all_data)
all_data_df.to_csv("/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/plots/all_metrics_df.csv", index=False)
print(all_data_df)


# -------------------------
# PLOTTING
# -------------------------

df = pd.read_csv("/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/plots/all_metrics_df.csv")
df["percent_downsample"] = df["downsample"] * 100

metrics = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1', 'auprc', 'auroc']

# -------------------------
# 1) COMBINED PLOT: Internal CV vs External Test (separate lines)
# -------------------------

# Define line styles for eval types
eval_type_styles = {
    'internal_cv': {'linestyle': '--', 'alpha': 0.7},
    'external_test': {'linestyle': '-', 'alpha': 1.0}
}

# Color palette for outcomes
outcome_colors = dict(zip(df['outcome'].unique(), sns.color_palette("tab10", n_colors=len(df['outcome'].unique()))))

fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 4 * len(metrics)), sharex=True)

if len(metrics) == 1:
    axes = [axes]

for ax, metric in zip(axes, metrics):
    mean_col = f"{metric}_mean"
    low_col = f"{metric}_ci_low"
    high_col = f"{metric}_ci_high"

    for outcome in df['outcome'].unique():
        color = outcome_colors[outcome]

        for eval_type in ['internal_cv', 'external_test']:
            subset = df[(df['outcome'] == outcome) & (df['eval_type'] == eval_type)]
            if len(subset) == 0:
                continue

            d_sorted = subset.sort_values("downsample")
            style = eval_type_styles[eval_type]

            label = f"{outcome} ({eval_type.replace('_', ' ')})"

            ax.plot(
                d_sorted["percent_downsample"],
                d_sorted[mean_col],
                label=label,
                color=color,
                linestyle=style['linestyle'],
                alpha=style['alpha']
            )

            ax.fill_between(
                d_sorted["percent_downsample"],
                d_sorted[low_col],
                d_sorted[high_col],
                alpha=0.1,
                color=color
            )

    ax.set_title(metric)
    ax.set_xlabel("Percentage of full dataset")
    ax.set_ylabel(metric)
    ax.legend(title="Outcome (Eval Type)", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig("/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/plots/metric_plots_combined.png", bbox_inches='tight')
plt.close()


# -------------------------
# 2) SIDE-BY-SIDE PLOTS: Internal CV vs External Test
# -------------------------

for metric in metrics:
    mean_col = f"{metric}_mean"
    low_col = f"{metric}_ci_low"
    high_col = f"{metric}_ci_high"

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)

    for ax, eval_type in zip(axes, ['internal_cv', 'external_test']):
        subset_eval = df[df['eval_type'] == eval_type]

        for outcome, d in subset_eval.groupby("outcome"):
            d_sorted = d.sort_values("downsample")

            ax.plot(
                d_sorted["percent_downsample"],
                d_sorted[mean_col],
                label=outcome,
                color=outcome_colors[outcome]
            )

            ax.fill_between(
                d_sorted["percent_downsample"],
                d_sorted[low_col],
                d_sorted[high_col],
                alpha=0.2,
                color=outcome_colors[outcome]
            )

        title_suffix = "Internal CV" if eval_type == "internal_cv" else "External Test"
        ax.set_title(f"{metric} - {title_suffix}")
        ax.set_xlabel("Percentage of full dataset")
        ax.set_ylabel(metric)
        ax.legend(title="Outcome")

    plt.tight_layout()
    plt.savefig(f"/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/plots/{metric}_side_by_side.png")
    plt.close()


# -------------------------
# 3) INDIVIDUAL FIGURES FOR EACH METRIC (by eval type)
# -------------------------

for eval_type in ['internal_cv', 'external_test']:
    subset_eval = df[df['eval_type'] == eval_type]

    for metric in metrics:
        mean_col = f"{metric}_mean"
        low_col = f"{metric}_ci_low"
        high_col = f"{metric}_ci_high"

        plt.figure(figsize=(8, 4))

        for outcome, d in subset_eval.groupby("outcome"):
            d_sorted = d.sort_values("downsample")

            plt.plot(
                d_sorted["percent_downsample"],
                d_sorted[mean_col],
                label=outcome
            )

            plt.fill_between(
                d_sorted["percent_downsample"],
                d_sorted[low_col],
                d_sorted[high_col],
                alpha=0.2
            )

        title_suffix = "Internal CV" if eval_type == "internal_cv" else "External Test"
        plt.title(f"Downsampling performance for {metric} ({title_suffix})")
        plt.xlabel("Percentage of full dataset")
        plt.ylabel(metric)
        plt.legend(title="Outcome")
        plt.tight_layout()

        plt.savefig(f"/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/plots/{metric}_{eval_type}.png")
        plt.close()


# -------------------------
# 4) STATISTICS: Slopes for both Internal CV and External Test
# -------------------------

from scipy.stats import linregress
import math

metric_cols = [c for c in df.columns if c.endswith("_mean")]

results = []

for metric in metric_cols:
    metric_name = metric.replace("_mean", "")

    for outcome_name, df_outcome in df.groupby("outcome"):
        for eval_type in ['internal_cv', 'external_test']:
            df_subset = df_outcome[df_outcome['eval_type'] == eval_type]

            if len(df_subset) < 2:
                continue

            X = df_subset["downsample"].values
            Y = df_subset[metric].values

            reg = linregress(X, Y)

            results.append({
                "metric": metric_name,
                "outcome": outcome_name,
                "eval_type": eval_type,
                "slope": reg.slope,
                "p_value": reg.pvalue
            })

results_df = pd.DataFrame(results)

def p_to_star(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return ""

results_df["stars"] = results_df["p_value"].apply(p_to_star)

print("\n=== Regression Results ===")
print(results_df)

results_df.to_csv("/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/plots/regression_results.csv", index=False)


# -------------------------
# 5) SLOPE PLOTS: Side-by-side for Internal CV vs External Test
# -------------------------

metrics_unique = results_df["metric"].unique()
n_metrics = len(metrics_unique)

cols = 2
rows = math.ceil(n_metrics / cols)

for eval_type in ['internal_cv', 'external_test']:
    subset_results = results_df[results_df['eval_type'] == eval_type]

    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics_unique):
        subset = subset_results[subset_results["metric"] == metric]

        bars = ax.bar(subset["outcome"], subset["slope"])

        for bar, star in zip(bars, subset["stars"]):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                star,
                ha="center",
                va="bottom",
                fontsize=13
            )

        ax.set_title(metric, fontsize=14)
        ax.set_xlabel("Outcome")
        ax.set_ylabel("Slope")
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

    for j in range(len(metrics_unique), len(axes)):
        fig.delaxes(axes[j])

    title_suffix = "Internal CV" if eval_type == "internal_cv" else "External Test"
    fig.suptitle(f"Slopes by Outcome ({title_suffix})", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(f"/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/plots/slopes_{eval_type}.png", bbox_inches='tight')
    plt.close()


# -------------------------
# 6) COMPARISON PLOT: Internal CV vs External Test slopes side-by-side
# -------------------------

fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
axes = axes.flatten()

bar_width = 0.35

for ax, metric in zip(axes, metrics_unique):
    subset_internal = results_df[(results_df["metric"] == metric) & (results_df["eval_type"] == "internal_cv")]
    subset_external = results_df[(results_df["metric"] == metric) & (results_df["eval_type"] == "external_test")]

    outcomes_list = subset_internal["outcome"].tolist()
    x = np.arange(len(outcomes_list))

    bars1 = ax.bar(x - bar_width/2, subset_internal["slope"].values, bar_width, label='Internal CV', alpha=0.8)
    bars2 = ax.bar(x + bar_width/2, subset_external["slope"].values, bar_width, label='External Test', alpha=0.8)

    # Add stars for internal CV
    for bar, star in zip(bars1, subset_internal["stars"]):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height, star, ha="center", va="bottom", fontsize=10)

    # Add stars for external test
    for bar, star in zip(bars2, subset_external["stars"]):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height, star, ha="center", va="bottom", fontsize=10)

    ax.set_title(metric, fontsize=14)
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Slope")
    ax.set_xticks(x)
    ax.set_xticklabels(outcomes_list, rotation=45, ha='right')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.legend()

for j in range(len(metrics_unique), len(axes)):
    fig.delaxes(axes[j])

fig.suptitle("Slopes Comparison: Internal CV vs External Test", fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig("/gpfs/data/pearson-lab/PERSONAL/saideep/projects/COG_NEUROBLASTOMA_2025/plots/slopes_comparison.png", bbox_inches='tight')
plt.close()

print("\nAll plots saved!")
