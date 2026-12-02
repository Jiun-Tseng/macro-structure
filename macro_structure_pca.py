"""
Macro Structure: population-genetics PCA for global markets.

  Step 1  Weekly returns for 30 ETFs (country stocks, bonds, gold) since 2008.
  Step 2  "Ancestry maps": one PC1-vs-PC2 map per year, one dot per asset.
  Step 3  Rolling PCA: how many PCs beat noise (Marchenko-Pastur and a
          shuffle test), PC1's share, and Treasuries' loading on PC1.

    python macro_structure_pca.py          # real data -> ./output/
    python macro_structure_pca.py --demo   # synthetic data -> ./output_demo/

Glossary
  loading     Correlation between an asset's returns and a PC (-1 to +1).
  eigenvalue  Variance a PC explains; on a correlation matrix they sum to N
              assets, so eigenvalue / N = share of variance.
  noise edge  Largest eigenvalue expected from pure noise. A PC above it is "real".
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from timeline_chart import plot_annotated_timeline

# ticker: (name, group). All trade from early 2008. Later-starting ETFs can be
# added: each window uses whichever assets have a full history in it.
UNIVERSE = {
    "SPY": ("US", "Americas & Asia-Pac developed"),
    "EWC": ("Canada", "Americas & Asia-Pac developed"),
    "EWJ": ("Japan", "Americas & Asia-Pac developed"),
    "EWA": ("Australia", "Americas & Asia-Pac developed"),
    "EWH": ("Hong Kong", "Americas & Asia-Pac developed"),
    "EWS": ("Singapore", "Americas & Asia-Pac developed"),
    "EWU": ("UK", "Europe developed"),
    "EWG": ("Germany", "Europe developed"),
    "EWQ": ("France", "Europe developed"),
    "EWL": ("Switzerland", "Europe developed"),
    "EWN": ("Netherlands", "Europe developed"),
    "EWP": ("Spain", "Europe developed"),
    "EWI": ("Italy", "Europe developed"),
    "EWD": ("Sweden", "Europe developed"),
    "EWY": ("Korea", "Emerging"),
    "EWT": ("Taiwan", "Emerging"),
    "FXI": ("China", "Emerging"),
    "EWZ": ("Brazil", "Emerging"),
    "EWW": ("Mexico", "Emerging"),
    "ECH": ("Chile", "Emerging"),
    "EZA": ("South Africa", "Emerging"),
    "TUR": ("Turkey", "Emerging"),
    "TLT": ("US Treasuries 20y+", "Bonds & gold"),
    "IEF": ("US Treasuries 7-10y", "Bonds & gold"),
    "TIP": ("US TIPS", "Bonds & gold"),
    "LQD": ("US IG credit", "Bonds & gold"),
    "HYG": ("US high yield", "Bonds & gold"),
    "EMB": ("EM USD bonds", "Bonds & gold"),
    "BWX": ("Intl govt bonds", "Bonds & gold"),
    "GLD": ("Gold", "Bonds & gold"),
}

# Color follows the group, never its rank.
GROUP_COLORS = {
    "Americas & Asia-Pac developed": "#257de0",
    "Europe developed": "#f47230",
    "Emerging": "#00b894",
    "Bonds & gold": "#f2a600",
}
# Display names for the legend only; the keys above are written to the CSV.
GROUP_LABELS = {
    "Americas & Asia-Pac developed": "Developed: Americas and Asia-Pacific",
    "Europe developed": "Developed: Europe",
    "Emerging": "Emerging markets",
    "Bonds & gold": "Bonds and gold",
}
SOURCE = "Source: Yahoo Finance weekly returns"
DEMO_SOURCE = "Source: synthetic demo data (not market data)"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

START = "2008-04-01"
OUT = "output"


def load_weekly_returns(start=START, cache="prices_cache.csv"):
    """Download (or read cached) adjusted closes; return Friday-to-Friday returns.
    Weekly, not daily: Asia and Europe close hours before the US, which makes
    daily correlations look too low."""
    if os.path.exists(cache):
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        raw = yf.download(list(UNIVERSE), start=start, auto_adjust=True, progress=False)
        prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        prices = prices.dropna(how="all")
        if prices.empty:
            raise RuntimeError("yfinance returned no data; not writing a cache. "
                               "Retry later or build prices_cache.csv from another source.")
        prices.to_csv(cache)
    weekly = prices.resample("W-FRI").last()
    # Drop the unfinished current week (labelled with a future Friday).
    weekly = weekly[weekly.index <= prices.index[-1]]
    rets = weekly.pct_change(fill_method=None).iloc[1:]
    return rets[[t for t in UNIVERSE if t in rets.columns]]


# --- PCA helpers -----------------------------------------------------------

def pca_corr(window):
    """Correlation-matrix PCA (so volatile assets don't dominate).
    Returns eigenvalues, largest first, and loadings = asset-PC correlations."""
    X = window.dropna(axis=1, how="any")
    Z = (X - X.mean()) / X.std(ddof=1)
    C = np.corrcoef(Z.values, rowvar=False)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    loadings = pd.DataFrame(vecs * np.sqrt(np.clip(vals, 0, None)),
                            index=X.columns,
                            columns=[f"PC{i+1}" for i in range(len(vals))])
    return vals, loadings


def anchor_signs(loadings):
    """Fix PCA's arbitrary sign: SPY loads positive on PC1 ("risk-on"), TLT
    positive on PC2. This fixes signs, not order: PC2 and PC3 can swap."""
    L = loadings.copy()
    for pc, anchor in [("PC1", "SPY"), ("PC2", "TLT")]:
        if pc in L and anchor in L.index and L.loc[anchor, pc] < 0:
            L[pc] = -L[pc]
    return L


def mp_edge(n_assets, n_weeks):
    """Marchenko-Pastur noise edge for a correlation matrix (the market
    counterpart of the Tracy-Widom test in Patterson, Price & Reich 2006)."""
    q = n_assets / n_weeks
    return (1 + np.sqrt(q)) ** 2


def shuffle_edge(window, n_shuffles=50, pct=95, rng=None):
    """Permutation-test noise edge: shuffle each asset's weeks independently
    (kills co-movement, keeps fat tails) and take the 95th percentile of the
    largest eigenvalue."""
    rng = rng or np.random.default_rng(0)
    X = window.dropna(axis=1, how="any").values
    tops = []
    for _ in range(n_shuffles):
        Xs = np.column_stack([rng.permutation(col) for col in X.T])
        tops.append(np.linalg.eigvalsh(np.corrcoef(Xs, rowvar=False))[-1])
    return np.percentile(tops, pct)


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=8)


# --- Step 2: ancestry-style maps -------------------------------------------

def ancestry_maps(rets, years, out_dir=OUT, source=SOURCE):
    """One panel per calendar year; each dot is an asset at (PC1, PC2) loading.
    Assets close together move together."""
    n = len(years)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 5.0 * nrows),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    rows = []

    for ax, yr in zip(axes, years):
        vals, L = pca_corr(rets.loc[str(yr)])
        L = anchor_signs(L)
        N = len(vals)
        share1, share2 = vals[0] / N, vals[1] / N

        for g, color in GROUP_COLORS.items():
            idx = [t for t in L.index if UNIVERSE[t][1] == g]
            ax.scatter(L.loc[idx, "PC1"], L.loc[idx, "PC2"], s=46, color=color,
                       edgecolor="white", linewidth=1.2, zorder=3, label=GROUP_LABELS[g])
        # Label bonds & gold always, stock ETFs only if they stand apart.
        xy = L[["PC1", "PC2"]].values
        dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        for i, t in enumerate(L.index):
            if UNIVERSE[t][1] == "Bonds & gold" or dist[i].min() > 0.07:
                ax.annotate(t, xy[i], xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color=TEXT_2)

        ax.axhline(0, color="#bdbdbd", lw=0.8, zorder=1)
        ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=1)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"{yr} (PC1: {share1:.0%}, PC2: {share2:.0%} of variance)",
                     fontsize=10, color=TEXT, loc="left")
        style_axes(ax)

        for t in L.index:
            rows.append({"year": yr, "ticker": t, "name": UNIVERSE[t][0],
                         "group": UNIVERSE[t][1], "PC1": L.loc[t, "PC1"],
                         "PC2": L.loc[t, "PC2"], "PC1_share": share1,
                         "PC2_share": share2})

    for ax in axes[n:]:
        ax.set_visible(False)
    for ax in axes[(nrows - 1) * ncols:]:
        ax.set_xlabel("PC1 loading (global equity factor)", fontsize=9, color=TEXT_2)
    for ax in axes[::ncols]:
        ax.set_ylabel("PC2 loading (interest-rate factor)", fontsize=9, color=TEXT_2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(f"Principal component maps of {rets.shape[1]} global ETFs, by year",
                 fontsize=13, color=TEXT, y=1.01)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.text(0.01, 0.0, f"{source}; author's calculations. "
             "Each panel uses one calendar year of data.",
             fontsize=8, color=TEXT_2, ha="left", va="bottom")
    path = os.path.join(out_dir, "step2_ancestry_maps.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "step2_loadings_by_year.csv"), index=False)
    return path


# --- Step 3: how many forces are real, over time ---------------------------

def count_real_forces(rets, window_weeks=104, short_window=52, n_shuffles=50,
                      out_dir=OUT, source=SOURCE):
    """Rolling PCA using only the past `window_weeks` weeks at each date.
    Records PC1's share (high = diversification failing) and how many PCs beat
    the Marchenko-Pastur and shuffle noise edges. 104 weeks because with ~30
    assets a 52-week edge is near 3, too harsh on the smaller forces.
    PC1's share is also computed on `short_window` weeks (no noise test
    needed), which starts in April 2009 and so shows the 2008 crash."""
    short = {}
    for end in range(short_window, len(rets) + 1):
        vals, _ = pca_corr(rets.iloc[end - short_window:end])
        short[rets.index[end - 1]] = vals[0] / len(vals)
    pc1_short = pd.Series(short, name=f"pc1_share_{short_window}w")

    rng = np.random.default_rng(1)
    records = []
    for end in range(window_weeks, len(rets) + 1):
        window = rets.iloc[end - window_weeks:end]
        vals, L = pca_corr(window)
        N = len(vals)
        mp = mp_edge(N, window_weeks)
        # Laloux et al. (1999): PC1 soaks up variance, leaving less for noise.
        # Applied to both edges so the two tests are comparable.
        mp_adj = mp * (1 - vals[0] / N)
        sh = shuffle_edge(window, n_shuffles=n_shuffles, rng=rng) * (1 - vals[0] / N)
        L = anchor_signs(L)
        records.append({
            "date": rets.index[end - 1],
            "n_assets": N,
            "pc1_share": vals[0] / N,
            "top3_share": vals[:3].sum() / N,
            "mp_edge": mp,
            "n_real_mp": int((vals > mp).sum()),
            "n_real_mp_adjusted": int((vals > mp_adj).sum()),
            "shuffle_edge": sh,
            "n_real_shuffle": int((vals > sh).sum()),
            "TLT_on_PC1": L.loc["TLT", "PC1"] if "TLT" in L.index else np.nan,
        })
    # Outer join: the 52-week rows before the first 104-week window stay blank.
    df = pc1_short.to_frame().join(pd.DataFrame(records).set_index("date"), how="outer")
    df.index.name = "date"
    df.to_csv(os.path.join(out_dir, "step3_rolling_pca.csv"))

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(11, 9), sharex=True,
                                     gridspec_kw={"height_ratios": [1.1, 1, 0.9]})
    blue, orange, aqua = "#257de0", "#f47230", "#00b894"

    a1.plot(df.index, df["pc1_share"], color=blue, lw=2,
            label=f"{window_weeks}-week window")
    a1.plot(df.index, df[pc1_short.name], color=aqua, lw=1.4,
            label=f"{short_window}-week window (faster signal)")
    a1.legend(frameon=False, fontsize=9, loc="lower left")
    a1.set_ylabel("Variance explained\nby PC1", fontsize=9, color=TEXT_2)
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a1.set_title("Risk concentration: share of total variance explained by PC1",
                 fontsize=10, color=TEXT, loc="left")

    a2.step(df.index, df["n_real_shuffle"], where="post", color=blue, lw=2,
            label="Permutation (shuffle) test")
    a2.step(df.index, df["n_real_mp_adjusted"], where="post", color=orange, lw=2,
            label="Marchenko–Pastur (adjusted for PC1)")
    a2.set_ylabel("Components above\nnoise threshold", fontsize=9, color=TEXT_2)
    a2.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    a2.legend(frameon=False, fontsize=9, loc="lower right", ncol=2,
              bbox_to_anchor=(1.0, 1.0))
    a2.set_title("Number of significant principal components",
                 fontsize=10, color=TEXT, loc="left")

    a3.plot(df.index, df["TLT_on_PC1"], color=blue, lw=2)
    a3.axhline(0, color="#9c9c9c", lw=1)
    a3.set_ylabel("TLT loading\non PC1", fontsize=9, color=TEXT_2)
    a3.set_title("Equity–Treasury relationship: negative loading = hedges equities, positive = moves with equities",
                 fontsize=10, color=TEXT, loc="left")

    for ax in (a1, a2, a3):
        style_axes(ax)
    fig.suptitle(f"Rolling PCA of {int(df['n_assets'].median())} global ETFs: "
                 f"{window_weeks}-week windows, with {short_window}-week PC1 share",
                 fontsize=13, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.text(0.01, 0.0, f"{source}, {rets.index[0]:%B %Y} to {rets.index[-1]:%B %Y}; "
             "author's calculations. Rolling windows use only past data.",
             fontsize=8, color=TEXT_2, ha="left", va="bottom")
    path = os.path.join(out_dir, "step3_real_forces.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df, path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true", help="use simulated data (no internet)")
    p.add_argument("--window", type=int, default=104, help="rolling window in weeks")
    p.add_argument("--years", default="2008,2011,2014,2018,2020,2022",
                   help="years to map in step 2")
    args = p.parse_args()

    if args.demo:
        from demo_data import simulate_weekly_returns
        out_dir, rets = "output_demo", simulate_weekly_returns(UNIVERSE, START)
        source = DEMO_SOURCE
    else:
        out_dir, rets = OUT, load_weekly_returns()
        source = SOURCE
    os.makedirs(out_dir, exist_ok=True)
    print(f"Step 1: {rets.shape[1]} assets, {rets.shape[0]} weeks "
          f"({rets.index[0].date()} to {rets.index[-1].date()})")

    years = [int(y) for y in args.years.split(",")]
    print("Step 2:", ancestry_maps(rets, years, out_dir=out_dir, source=source))

    df, path = count_real_forces(rets, window_weeks=args.window, out_dir=out_dir,
                                 source=source)
    print("Step 3:", path)
    csv = os.path.join(out_dir, "step3_rolling_pca.csv")
    print("Step 3b:", plot_annotated_timeline(csv, os.path.join(out_dir, "step3_annotated_timeline.png")))
    print("\nYearly averages:")
    summary = df[["pc1_share_52w", "pc1_share", "n_real_shuffle", "n_real_mp_adjusted",
                  "TLT_on_PC1"]].groupby(df.index.year).mean().round(2)
    print(summary.to_string())


if __name__ == "__main__":
    main()
