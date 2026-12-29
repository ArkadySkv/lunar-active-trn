import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
plt.subplots_adjust(wspace=0.32)

labels = ["Industry EKF\n+ ZEM/ZEV", "True SOCP\nLCvx PDG", "Ours (Active-\nTRN + HJB)"]
colors = ["#d95f02", "#7570b3", "#1b9e77"]

# Panel (a): Mean & P99 Landing Miss (m)
x = np.arange(len(labels))
w = 0.35
mean_miss = [1.04, 16.96, 0.90]
p99_miss  = [2.83, 65.66, 3.55]

b1 = axes[0].bar(x - w/2, mean_miss, width=w, color=colors, edgecolor="black", lw=0.6, label="Mean Miss")
b2 = axes[0].bar(x + w/2, p99_miss,  width=w, color=colors, edgecolor="black", lw=0.6, alpha=0.55, hatch="//", label="P99 Miss")
axes[0].axhline(5.0, color="#e7298a", linestyle="--", lw=1.3, label="Artemis Limit (5.0 m)")
axes[0].set_yscale("log")
axes[0].set_ylim(0.3, 180)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, fontsize=8.0)
axes[0].set_ylabel("Landing Miss Distance (m, log)")
axes[0].set_title("(a) Mean & P99 Miss (N = 500)")
axes[0].grid(True, axis="y", alpha=0.3)
axes[0].legend(loc="upper left", fontsize=7.2)
for bar, v in zip(b1, mean_miss):
    axes[0].text(bar.get_x() + bar.get_width()/2, v * 1.18, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
for bar, v in zip(b2, p99_miss):
    axes[0].text(bar.get_x() + bar.get_width()/2, v * 1.18, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)

# Panel (b): Touchdown Vertical Speed Vz (m/s)
vz_vals = [21.34, 2.81, 0.37]
bars_b = axes[1].bar(labels, vz_vals, width=0.52, color=colors, edgecolor="black", lw=0.6)
axes[1].axhline(1.5, color="#e7298a", linestyle="--", lw=1.3, label="Gear Limit (1.5 m/s)")
axes[1].set_yscale("log")
axes[1].set_ylim(0.15, 65)
axes[1].tick_params(axis="x", labelsize=8.0)
axes[1].set_ylabel("Touchdown Speed Vz (m/s, log)")
axes[1].set_title("(b) Touchdown Speed (N = 500)")
axes[1].grid(True, axis="y", alpha=0.3)
axes[1].legend(loc="upper right", fontsize=7.5)
for bar, v in zip(bars_b, vz_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, v * 1.22, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

# Panel (c): Propellant Burned (kg) & Safe Landing Rate (%)
fuel_vals = [34.4, 127.5, 40.8]
safe_rates = ["0.0% Safe\n(Crash)", "0.8% Safe\n(Hard)", "99.2% Safe\n(Soft)"]
bars_c = axes[2].bar(labels, fuel_vals, width=0.52, color=colors, edgecolor="black", lw=0.6)
axes[2].set_ylim(0, 162)
axes[2].tick_params(axis="x", labelsize=8.0)
axes[2].set_ylabel("Mean Propellant Burned (kg)")
axes[2].set_title("(c) Propellant & Soft-Landing Rate")
axes[2].grid(True, axis="y", alpha=0.3)
for bar, v, sr in zip(bars_c, fuel_vals, safe_rates):
    axes[2].text(bar.get_x() + bar.get_width()/2, v + 3.0, f"{v:.1f} kg\n({sr})", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

fig.savefig("paper/figures/fig5_500mc_socp_comparison.pdf")
fig.savefig("paper/figures/fig5_500mc_socp_comparison.png")
plt.close(fig)
print("Generated paper/figures/fig5_500mc_socp_comparison.pdf!")
