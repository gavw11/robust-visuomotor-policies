from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
COLORS = {"chunk": "tab:blue", "even": "tab:orange", "mean": "tab:green", "median": "tab:red", "oracle": "tab:purple", "simple": "tab:brown", "plan": "tab:pink"}


def curve_plot(summary):
    s = summary[summary["stage"].isin(["curve", "oracle"]) & (summary["kind"] == "blank") & (summary["seed"] == 1)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode, g in s.groupby("mode"):
        g = g.sort_values("duration")
        ax.errorbar(g["duration"], g["rate"], yerr=[g["rate"] - g["low"], g["high"] - g["rate"]],
                    marker="o", capsize=3, label=mode, color=COLORS[mode])
    ax.set_xscale("symlog", linthresh=5)
    ax.set_xlabel("glitch duration (steps)")
    ax.set_ylabel("success rate")
    ax.legend()
    fig.savefig("figures/curve.png", dpi=200)
    plt.close(fig)


def curve_by_seed(summary):
    s = summary[summary["stage"].isin(["curve", "curve23"]) & (summary["kind"] == "blank")]
    seeds = sorted(s["seed"].unique())
    if len(seeds) < 2:
        return
    fig, axes = plt.subplots(1, len(seeds), figsize=(4.5 * len(seeds), 4.2), sharey=True)
    for ax, seed in zip(axes, seeds):
        for mode, g in s[s["seed"] == seed].groupby("mode"):
            g = g.sort_values("duration")
            ax.errorbar(g["duration"], g["rate"], yerr=[g["rate"] - g["low"], g["high"] - g["rate"]],
                        marker="o", capsize=3, label=mode, color=COLORS[mode])
        ax.set_xscale("symlog", linthresh=5)
        ax.set_title(f"seed {seed}")
        ax.set_xlabel("glitch duration (steps)")
    axes[0].set_ylabel("success rate")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("figures/curve_by_seed.png", dpi=200)
    plt.close(fig)


def error_vs_share():
    rows = []
    for f in Path("results/runs/error").glob("*/rvp.npz"):
        parts = f.parent.name.split("_")
        d = np.load(f)
        if len(parts) != 3 or "action_error" not in d or "share" not in d:
            continue
        share, err = d["share"].ravel(), d["action_error"].ravel()
        keep = (share > 0) & np.isfinite(err)
        rows.append(pd.DataFrame({"mode": parts[1], "share": share[keep], "error": err[keep]}))
    if not rows:
        return
    df = pd.concat(rows)
    df["bin"] = np.minimum(np.floor(df["share"] * 10 + 1e-9), 9) / 10 + 0.05
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode, g in df.groupby("mode"):
        m = g.groupby("bin")["error"].mean()
        ax.plot(m.index, m.values, marker="o", label=mode, color=COLORS[mode])
    ax.axvline(0.5, color="gray", linestyle=":")
    ax.set_xlabel("share of voting plans from black images")
    ax.set_ylabel("action error")
    ax.legend()
    fig.savefig("figures/error_vs_share.png", dpi=200)
    plt.close(fig)


def drift_and_shared(eps):
    c = eps[eps["kind"] == "blank"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col, label in zip(axes, ["drift", "shared"], ["arm drift", "shared error"]):
        if col in c:
            m = c[c["stage"] == {"drift": "curve", "shared": "error"}[col]].groupby(["mode", "duration"])[col].mean().reset_index().dropna()
            for mode, g in m.groupby("mode"):
                ax.plot(g["duration"], g[col], marker="o", label=mode, color=COLORS[mode])
            ax.legend()
        ax.set_xscale("symlog", linthresh=5)
        ax.set_xlabel("glitch duration (steps)")
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.savefig("figures/drift_and_shared.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    curve_plot(pd.read_csv("results/summary.csv"))
    curve_by_seed(pd.read_csv("results/summary.csv"))
    error_vs_share()
    drift_and_shared(pd.read_csv("results/episodes.csv"))
    print("saved the graphs in figures/")
