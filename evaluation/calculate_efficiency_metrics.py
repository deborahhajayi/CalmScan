from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# File paths
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "efficiency_results"
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load results
results = pd.read_csv(RESULTS_DIR / "efficiency_results.csv")

# Keep successful rows only
if "error" in results.columns:
    df = results[
        results["error"].isna() | (results["error"].astype(str).str.strip() == "")
    ].copy()
else:
    df = results.copy()

print("Total requests:", len(results))
print("Successful:", len(df))
print("Failed:", len(results) - len(df))

if df.empty:
    raise ValueError("No successful results found.")

if not df["id"].is_unique:
    raise ValueError("Duplicate post IDs found in successful results.")

# Derived metric
df["other_overhead_s"] = (
    df["total_execution_time_s"]
    - df["classification_time_s"]
    - df["generation_time_s"]
)

# Measurements to summarize
metrics = [
    "char_count",
    "qwen_prompt_tokens",
    "qwen_output_tokens",
    "classification_time_s",
    "generation_time_s",
    "other_overhead_s",
    "total_execution_time_s",
    "load_duration_s",
    "prompt_eval_duration_s",
    "eval_duration_s",
    "python_mean_cpu_percent",
    "ollama_mean_cpu_percent",
    "combined_mean_cpu_percent",
    "python_peak_rss_mib",
    "ollama_peak_rss_mib",
    "combined_peak_rss_mib"
]

# Check for missing values in successful rows
if df[metrics].isna().any().any():
    raise ValueError("Successful requests contain missing measurements.")

# Overall descriptive statistics
summary = df[metrics].agg(
    ["count", "mean", "std", "median", "min", "max"]
).T

summary.to_csv(
    RESULTS_DIR / "efficiency_summary.csv",
    index_label="metric"
)

print("\nOverall statistics:")
print(summary.round(3).to_string())

# Group summaries
order = ["short", "medium", "long"]

groups = df.groupby("length_group")[metrics]
means = groups.mean().reindex(order)
stds = groups.std().reindex(order)
counts = df.groupby("length_group").size().reindex(order, fill_value=0)

means.to_csv(RESULTS_DIR / "efficiency_group_means.csv")
stds.to_csv(RESULTS_DIR / "efficiency_group_sd.csv")

print("\nSuccessful posts by group:")
print(counts.to_string())

print("\nMean values by length group:")
print(means.T.round(3).to_string())

# Share of total execution time
total = df["total_execution_time_s"].sum()
classification_share = 100 * df["classification_time_s"].sum() / total
generation_share = 100 * df["generation_time_s"].sum() / total
overhead_share = 100 * df["other_overhead_s"].sum() / total

print("\nShare of total execution time:")
print(f"Classification: {classification_share:.2f}%")
print(f"Generation: {generation_share:.2f}%")
print(f"Other overhead: {overhead_share:.2f}%")


from scipy.stats import t

# Combined two-panel figure
fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(12, 5),
    layout="constrained"
)

# ---------------------------------------------
# Panel (a): Stacked execution time
# ---------------------------------------------

x = np.arange(len(order))

classification_means = means["classification_time_s"].values
generation_means = means["generation_time_s"].values
overhead_means = means["other_overhead_s"].values
total_means = means["total_execution_time_s"].values
total_stds = stds["total_execution_time_s"].values

ax1.bar(
    x,
    classification_means,
    width=0.6,
    label="Classification",
    color="#1f77b4"
)

ax1.bar(
    x,
    generation_means,
    width=0.6,
    bottom=classification_means,
    label="Response generation",
    color="#ff7f0e"
)

ax1.bar(
    x,
    overhead_means,
    width=0.6,
    bottom=classification_means + generation_means,
    color="#b0b0b0"
)

# Error bars represent SD of total execution time
ax1.errorbar(
    x,
    total_means,
    yerr=total_stds,
    fmt="none",
    ecolor="black",
    capsize=4,
    linewidth=1.2
)

# Position total labels ABOVE error bars
for i, total_val in enumerate(total_means):

    ax1.annotate(
        f"{total_val:.2f} s",
        xy=(x[i], total_val + total_stds[i]),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10
    )

ax1.set_xticks(x)
ax1.set_xticklabels([
    f"{g.title()}\n(n={counts[g]})"
    for g in order
])

ax1.set_xlabel("Message length group")
ax1.set_ylabel("Execution time (s)")
ax1.set_title("(a) Execution time", loc="left")

# Leave enough room for labels and legend
ax1.set_ylim(
    0,
    max(total_means + total_stds) * 1.28
)

ax1.legend(
    loc="upper center",
    ncol=2,
    frameon=False,
    fontsize=9
)

# ---------------------------------------------
# Panel (b): CPU utilization regression
# ---------------------------------------------

x_vals = df["char_count"].to_numpy(dtype=float)
y_vals = df["combined_mean_cpu_percent"].to_numpy(dtype=float)

# Fit linear regression
slope, intercept = np.polyfit(x_vals, y_vals, 1)
y_hat = slope * x_vals + intercept

# Calculate R-squared
ss_res = np.sum((y_vals - y_hat) ** 2)
ss_tot = np.sum((y_vals - np.mean(y_vals)) ** 2)

r_squared = 1 - (ss_res / ss_tot)

# Regression line
x_grid = np.linspace(
    x_vals.min(),
    x_vals.max(),
    200
)

y_grid = slope * x_grid + intercept

# Calculate 95% confidence band
n = len(x_vals)
x_mean = np.mean(x_vals)
ssx = np.sum((x_vals - x_mean) ** 2)

s_err = np.sqrt(ss_res / (n - 2))

t_critical = t.ppf(0.975, df=n - 2)

conf = t_critical * s_err * np.sqrt(
    (1 / n) +
    ((x_grid - x_mean) ** 2 / ssx)
)

# Confidence band
ax2.fill_between(
    x_grid,
    y_grid - conf,
    y_grid + conf,
    color="#1f77b4",
    alpha=0.15,
    label="95% confidence band"
)

# Individual observations
ax2.scatter(
    x_vals,
    y_vals,
    color="#1f77b4",
    s=32,
    alpha=0.8,
    label="Observed requests"
)

# Regression line
ax2.plot(
    x_grid,
    y_grid,
    color="#1f77b4",
    linestyle="--",
    linewidth=1.8,
    label="Linear fit"
)

ax2.set_xlabel("Input message length (characters)")
ax2.set_ylabel("Mean CPU utilization (% of one core)")
ax2.set_title("(b) CPU utilization", loc="left")

ax2.legend(
    loc="upper left",
    frameon=False,
    fontsize=9
)

# Display R-squared
ax2.text(
    0.97,
    0.05,
    f"$R^2$ = {r_squared:.3f}",
    transform=ax2.transAxes,
    ha="right",
    va="bottom",
    fontsize=11
)

# ---------------------------------------------
# Consistent formatting across both panels
# ---------------------------------------------

for ax in (ax1, ax2):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.15)

    ax.tick_params(labelsize=10)

# Save combined figure
fig.savefig(
    FIGURES_DIR / "efficiency_combined.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Print regression results
print("\nCPU utilization regression:")
print(f"R-squared: {r_squared:.3f}")
print(f"Slope: {slope:.6f}")
print(f"Intercept: {intercept:.3f}")

print("\nAnalysis complete.")
print("Summary tables:", RESULTS_DIR)
print("Figures:", FIGURES_DIR)
