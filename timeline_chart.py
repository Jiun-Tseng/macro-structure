"""Annotated timeline: PC1 share of variance and TLT loading on PC1 (reads output/step3_rolling_pca.csv)."""
import sys
import pandas as pd
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID, HEDGE = "#191919", "#666666", "#e6e6e6", "#e6f4ee"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_annotated_timeline(csv_path="output/step3_rolling_pca.csv", out_path="output/step3_annotated_timeline.png"):
    R = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date")
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.15]})

    # Top: PC1 share of variance
    s52, s104 = R.pc1_share_52w.dropna(), R.pc1_share.dropna()
    a1.plot(s52.index, s52, color="#00b894", lw=1.6, label="52-week window")
    a1.plot(s104.index, s104, color="#257de0", lw=2.2, label="104-week window")
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a1.set_ylabel("Variance explained by PC1", color=TEXT2)
    a1.set_title("Risk concentration: share of total variance explained by PC1", loc="left", color=TEXT, fontsize=11)
    a1.legend(frameon=False, loc="lower left", ncol=2)
    picks = [(s52["2011":"2013"].idxmax(), "Euro crisis", 0.745),
             (s52["2017":"2018"].idxmin(), "2017 low-volatility period", 0.25),
             (s52["2020"].idxmax(), "Covid crash", 0.735)]
    for d, name, ty in picks:
        a1.annotate(f"{name} ({s52[d]:.0%})", (d, s52[d]), xytext=(d, ty), fontsize=8.5, color=TEXT, ha="center",
                    arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8))
    a1.set_ylim(0.20, 0.80)

    # Bottom: TLT loading on PC1
    y = R.TLT_on_PC1.dropna()
    a2.axhspan(-1.05, 0, color=HEDGE, zorder=0)
    a2.axhline(0, color="#9c9c9c", lw=1)
    a2.plot(y.index, y.values, color="#0f6e56", lw=2.2)
    a2.fill_between(y.index, 0, y.values, where=y.values > 0, color="#d03a3a", alpha=0.18)
    a2.set_ylabel("TLT loading on PC1", color=TEXT2)
    a2.set_title("Equity–Treasury relationship: negative loading = hedges equities (green); positive = moves with equities (red)",
                 loc="left", color=TEXT, fontsize=11)
    low = y.idxmin()
    p18 = y["2017":"2018"].idxmax()
    p24 = y["2022":"2025"].idxmax()
    cross = y["2022-01":][y["2022-01":] > 0].index[0]
    last = y.index[-1]
    yr = y[str(last.year)]
    pk = yr.idxmax()
    covid = y["2020-02":"2020-04"].idxmin()
    notes = [(low, f"Strongest hedge: {y[low]:+.2f}\n({low:%B %Y})".replace("+", "−") if y[low] < 0 else "", -0.95, "center", None),
             (y["2013-05":"2013-09"].idxmin(), "2013 taper tantrum:\nhedge weakens", -0.62, "left", pd.Timestamp("2014-09-01")),
             (p18, f"2017–18 rate hikes: weakening\n(peak {y[p18]:+.2f}, {p18:%B %Y})", 0.47, "center", None),
             (covid, "Feb 2020: Treasuries rally\nas equities fall", -0.85, "center", None),
             (cross, f"{cross:%B %Y}: loading\nturns positive", 0.42, "right", None),
             (p24, f"{p24:%B %Y} peak: {y[p24]:+.2f}\n(window covers {p24.year - 2}–{p24.strftime('%y')})", 0.64, "center", None),
             (last, f"{last:%b} {last.day}, {last.year}: {y[last]:+.2f}\n({last.year} peak {y[pk]:+.2f}, {pk:%B})", -0.35, "right", None)]
    for d, txt, ty, ha, tx in notes:
        a2.annotate(txt.replace("-0.", "−0."), (d, y[d]), xytext=(tx or d, ty), fontsize=8.5, color=TEXT, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8))
    a2.set_ylim(-1.05, 0.75)
    a2.set_xlabel("Window end date", color=TEXT2)
    for ax in (a1, a2):
        _style(ax)
    fig.tight_layout()
    fig.text(0.01, -0.012, f"Source: Yahoo Finance weekly returns, April 2008 to {last:%B %Y}; author's calculations. "
             "Rolling windows use only past data.", fontsize=8.5, color=TEXT2)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    plot_annotated_timeline(*sys.argv[1:3])
