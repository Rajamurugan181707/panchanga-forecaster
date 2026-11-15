"""Paper figures in two themes:
   figures/paper/*.png  white ground, black type (for the conference PDF)
   figures/dark/*.png   dark ground, pure white type (for reading on screen)
Colour-blind safe: blue vs orange only, and every series also differs by
line style / marker / hatch, so nothing depends on hue alone."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.experiment import run_world
from src.panchanga import muhurtham_flag, panchanga

BLUE, ORANGE, CYAN, VIOLET = "#3FA7FF", "#FF9F35", "#26D7C8", "#B07BFF"
BLUE_P, ORANGE_P, TEAL_P, PURPLE_P = "#1F6FB5", "#D9730D", "#178F86", "#7A4CC2"

THEMES = {
    "paper": dict(bg="white", ink="black", grid="#CCCCCC",
                  c=[BLUE_P, ORANGE_P, TEAL_P, PURPLE_P], soft="#555555"),
    "dark": dict(bg="#0A0E13", ink="#FFFFFF", grid="#25323F",
                 c=[BLUE, ORANGE, CYAN, VIOLET], soft="#9FB3C8"),
}


def style(theme):
    t = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"],
        "savefig.facecolor": t["bg"], "text.color": t["ink"],
        "axes.labelcolor": t["ink"], "axes.edgecolor": t["ink"],
        "xtick.color": t["ink"], "ytick.color": t["ink"],
        "grid.color": t["grid"], "font.size": 10, "axes.titlesize": 11,
        "legend.facecolor": t["bg"], "legend.edgecolor": t["grid"],
        "legend.labelcolor": t["ink"], "font.family": "DejaVu Sans",
    })
    return t


def save(fig, theme, name):
    os.makedirs(f"figures/{theme}", exist_ok=True)
    fig.savefig(f"figures/{theme}/{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_drift(theme):
    t = style(theme)
    idx = pd.date_range("2015-01-01", "2025-12-31")
    mf = muhurtham_flag(panchanga(idx))
    fig, ax = plt.subplots(figsize=(7, 3.0))
    for y in range(2015, 2026):
        d = mf[(mf.index.year == y) & (mf == 1)].index
        ax.scatter(d.dayofyear, np.full(len(d), y), s=9, marker="|",
                   color=t["c"][0], linewidths=1.4)
    ax.set_yticks(range(2015, 2026))
    ax.set_xlabel("Day of the Gregorian year")
    ax.set_title("Wedding-muhurtham days drift across Gregorian dates every year")
    months = pd.date_range("2021-01-01", periods=12, freq="MS")
    ax.set_xticks(months.dayofyear)
    ax.set_xticklabels(months.strftime("%b"))
    ax.grid(axis="x", alpha=0.6)
    ax.invert_yaxis()
    save(fig, theme, "fig1_drift")


def fig_bars(theme, res):
    t = style(theme)
    models = ["SN", "G", "G+H", "PAF"]
    labels = ["Seasonal naive", "Gregorian (G)", "G + holiday list", "PAF (ours)"]
    hatches = ["", "//", "..", "xx"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=False)
    for ax, metric, title in [(axes[0], "MAPE", "All test days"),
                              (axes[1], "MAPE_event", "Wedding / festival days")]:
        g = res.groupby(["h", "model"])[metric].agg(["mean", "std"])
        hs = sorted(res["h"].unique())
        w = 0.2
        for i, m in enumerate(models):
            mu = [g.loc[(h, m), "mean"] for h in hs]
            sd = [g.loc[(h, m), "std"] for h in hs]
            col = t["c"][0] if m == "PAF" else (t["c"][1] if m == "G+H" else t["soft"])
            ax.bar(np.arange(len(hs)) + (i - 1.5) * w, mu, w, yerr=sd,
                   color=col, edgecolor=t["ink"], hatch=hatches[i], linewidth=0.6,
                   error_kw=dict(ecolor=t["ink"], lw=0.8, capsize=2),
                   label=labels[i])
        ax.set_xticks(range(len(hs)))
        ax.set_xticklabels([f"{h}-day ahead" for h in hs])
        ax.set_ylabel("MAPE (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.6)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, theme, "fig3_mape")


def fig_window(theme, kept, sim):
    t = style(theme)
    _, te, pred_paf, _ = kept[(3, "PAF")]
    _, _, pred_gh, _ = kept[(3, "G+H")]
    td = pd.DatetimeIndex(te["target_date"])
    actual = np.exp(te["origin_lp"] + te["y"]).to_numpy()
    sel = (td >= "2024-01-10") & (td <= "2024-03-10")
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(td[sel], actual[sel], color=t["ink"], lw=1.6, label="Actual price")
    ax.plot(td[sel], np.exp(pred_gh[sel]), color=t["c"][1], lw=1.3, ls="--",
            marker="s", ms=2.5, label="G + holiday list")
    ax.plot(td[sel], np.exp(pred_paf[sel]), color=t["c"][0], lw=1.3, ls="-",
            marker="o", ms=2.5, label="PAF (ours)")
    wd = sim.index[(sim["true_wedding_day"] == 1)
                   & (sim.index >= "2024-01-10") & (sim.index <= "2024-03-10")]
    for i, d in enumerate(wd):
        ax.axvline(d, color=t["soft"], lw=0.7, ls=":",
                   label="Wedding day (hidden truth)" if i == 0 else None)
    ax.set_ylabel("Jasmine price (Rs/kg)")
    ax.set_title("3-day-ahead forecasts, Thai wedding season 2024 (world 0)")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(alpha=0.5)
    fig.autofmt_xdate()
    save(fig, theme, "fig2_window")


def fig_robust(theme, rob):
    t = style(theme)
    g = rob.pivot_table(index=["drop_rate", "seed"], columns="model",
                        values=["MAPE", "MAPE_event"])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for metric, col, ls, mk, lab in [("MAPE", t["c"][0], "-", "o", "All days"),
                                     ("MAPE_event", t["c"][1], "--", "s", "Event days")]:
        gain = 100 * (g[(metric, "G+H")] - g[(metric, "PAF")]) / g[(metric, "G+H")]
        s = gain.groupby(level=0).agg(["mean", "std"])
        ax.errorbar(100 * s.index, s["mean"], yerr=s["std"], color=col, ls=ls,
                    marker=mk, capsize=3, label=lab)
    ax.axhline(0, color=t["ink"], lw=0.8)
    ax.set_xlabel("Rule muhurthams the market ignores (%)")
    ax.set_ylabel("MAPE reduction vs G+H (%)")
    ax.set_title("Robustness to a wrong muhurtham rule")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.5)
    save(fig, theme, "fig4_robust")


def fig_importance(theme, imp):
    t = style(theme)
    top = imp.head(12)[::-1]
    block_style = {"lag": (t["soft"], ""), "g_": (t["soft"], "//"),
                   "h_": (t["c"][1], ".."), "p_": (t["c"][2], "\\\\"),
                   "m_": (t["c"][0], "xx")}
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for i, (name, row) in enumerate(top.iterrows()):
        key = next((k for k in block_style if name.startswith(k)), "lag")
        c, hch = block_style[key]
        ax.barh(i, row["mean"], xerr=row["std"], color=c, hatch=hch,
                edgecolor=t["ink"], linewidth=0.6,
                error_kw=dict(ecolor=t["ink"], lw=0.8))
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=8)
    ax.set_xlabel("Permutation importance (increase in MSE of log return)")
    ax.set_title("Top features of PAF (3-day horizon)")
    from matplotlib.patches import Patch
    names = {"lag": "price lags", "g_": "Gregorian", "h_": "holiday list",
             "p_": "panchanga", "m_": "muhurtham"}
    ax.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor=t["ink"], label=names[k])
                       for k, (c, h) in block_style.items()], fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.5)
    save(fig, theme, "fig5_importance")


def main():
    res = pd.read_csv("results/main_runs.csv")
    rob = pd.read_csv("results/robustness.csv")
    _, _, kept, sim = run_world(0, horizons=[3], models=["G+H", "PAF"], keep=True)
    model, te, _, cols = kept[(3, "PAF")]
    pi = permutation_importance(model, te[cols], te["y"], n_repeats=8,
                                random_state=0, scoring="neg_mean_squared_error")
    imp = (pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std},
                        index=cols).sort_values("mean", ascending=False))
    imp.to_csv("results/importance_h3_seed0.csv")
    for theme in THEMES:
        fig_drift(theme)
        fig_bars(theme, res)
        fig_window(theme, kept, sim)
        fig_robust(theme, rob)
        fig_importance(theme, imp)
    print(imp.head(15).round(5).to_string())


if __name__ == "__main__":
    main()
