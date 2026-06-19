"""
4_plot_results.py
------------------
Loads results.json and creates presentation-ready visuals:

1. Line graph: success rate vs weight (full sweep curve)
2. Bar chart: State Only vs Image Only vs GPC Best (the headline slide)
3. Printed summary table with improvement callout

Outputs:
  results_line_plot.png
  results_bar_chart.png
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# =========================
# CONFIG
# =========================
RESULTS_PATH      = "results.json"
LINE_PLOT_PATH     = "results_line_plot.png"
BAR_CHART_PATH      = "results_bar_chart.png"

# =========================
# LOAD RESULTS
# =========================
with open(RESULTS_PATH, "r") as f:
    results = json.load(f)

# convert to sorted lists
weights = sorted([float(w) for w in results.keys()])
success_rates = [results[str(w)] * 100 for w in weights]  # as percentage

state_only_rate = results["0.0"] * 100
image_only_rate = results["1.0"] * 100

best_w_str = max(results, key=results.get)
best_w = float(best_w_str)
best_rate = results[best_w_str] * 100

# =========================
# PRINT SUMMARY TABLE
# =========================
print("=" * 55)
print("GPC RESULTS SUMMARY")
print("=" * 55)
print(f"{'Weight (w)':<12}{'Success Rate':<15}{'Note'}")
print("-" * 55)
for w, sr in zip(weights, success_rates):
    note = ""
    if w == 0.0:
        note = "<- State only (blind)"
    elif w == 1.0:
        note = "<- Image only"
    if w == best_w:
        note = "<- BEST (GPC)"
    print(f"{w:<12.1f}{sr:<15.1f}{note}")
print("-" * 55)

best_single_expert = max(state_only_rate, image_only_rate)
improvement_pts = best_rate - best_single_expert
improvement_pct = (improvement_pts / best_single_expert * 100) if best_single_expert > 0 else float("inf")

print()
print(f"State Only (w=0.0)     : {state_only_rate:.1f}%")
print(f"Image Only (w=1.0)     : {image_only_rate:.1f}%")
print(f"GPC Best   (w={best_w}) : {best_rate:.1f}%")
print()
print(f"Improvement over best single expert: "
      f"+{improvement_pts:.1f} percentage points "
      f"({improvement_pct:.0f}% relative gain)")
print("=" * 55)
print()

# =========================
# STYLE
# =========================
plt.style.use("default")
COLOR_LINE   = "#4C72B0"
COLOR_BEST   = "#DD3333"
COLOR_STATE  = "#999999"
COLOR_IMAGE  = "#4C72B0"
COLOR_GPC    = "#2E8B57"

# =========================
# PLOT 1: LINE GRAPH (full sweep curve)
# =========================
fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(weights, success_rates, marker="o", color=COLOR_LINE,
        linewidth=2, markersize=6, label="Success Rate", zorder=2)

# highlight best point
ax.scatter([best_w], [best_rate], color=COLOR_BEST, s=180,
           zorder=5, marker="*", label=f"GPC Best (w={best_w})")

ax.annotate(
    f"GPC Best\nw={best_w}, {best_rate:.0f}%",
    xy=(best_w, best_rate),
    xytext=(best_w - 0.28, best_rate + 8),
    fontsize=11, fontweight="bold", color=COLOR_BEST,
    arrowprops=dict(arrowstyle="->", color=COLOR_BEST, lw=1.5),
)

# reference lines for the two single experts
ax.axhline(state_only_rate, color=COLOR_STATE, linestyle="--", linewidth=1.2, alpha=0.7)
ax.text(1.01, state_only_rate, f"State Only\n{state_only_rate:.0f}%",
        fontsize=9, color=COLOR_STATE, va="center")

ax.axhline(image_only_rate, color=COLOR_IMAGE, linestyle="--", linewidth=1.2, alpha=0.7)
ax.text(1.01, image_only_rate, f"Image Only\n{image_only_rate:.0f}%",
        fontsize=9, color=COLOR_IMAGE, va="center")

ax.set_xlabel("Weight w  (0 = State Only  →  1 = Image Only)", fontsize=11)
ax.set_ylabel("Success Rate (%)", fontsize=11)
ax.set_title("Combining Two Experts Outperforms Either Alone\n(GPC Weight Sweep on PushT)",
             fontsize=13, fontweight="bold")
ax.set_xlim(-0.05, 1.15)
ax.set_ylim(0, max(success_rates) + 20)
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left", fontsize=10)

plt.tight_layout()
plt.savefig(LINE_PLOT_PATH, dpi=150)
plt.close()
print(f"Saved: {LINE_PLOT_PATH}")

# =========================
# PLOT 2: BAR CHART (headline comparison)
# =========================
fig, ax = plt.subplots(figsize=(7, 6))

labels = ["State Only\n(blind)", "Image Only", f"GPC Combined\n(w={best_w}, best)"]
values = [state_only_rate, image_only_rate, best_rate]
colors = [COLOR_STATE, COLOR_IMAGE, COLOR_GPC]

bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="black", linewidth=0.8)

# value labels on top of bars
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5,
             f"{val:.0f}%", ha="center", fontsize=13, fontweight="bold")

ax.set_ylabel("Success Rate (%)", fontsize=11)
ax.set_title("GPC Beats Either Expert Alone", fontsize=14, fontweight="bold")
ax.set_ylim(0, max(values) + 15)
ax.grid(True, axis="y", alpha=0.3)

# improvement callout box
callout = (f"+{improvement_pts:.0f} pts over best single expert\n"
           f"({improvement_pct:.0f}% relative gain)")
ax.text(0.5, 0.93, callout, transform=ax.transAxes,
        fontsize=11, fontweight="bold", color=COLOR_GPC,
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#EAFBEF", edgecolor=COLOR_GPC))

plt.tight_layout()
plt.savefig(BAR_CHART_PATH, dpi=150)
plt.close()
print(f"Saved: {BAR_CHART_PATH}")

print()
print("Done. Use results_bar_chart.png as the headline slide,")
print("and results_line_plot.png as the supporting/backup slide.")
