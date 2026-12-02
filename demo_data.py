"""Synthetic returns for `macro_structure_pca.py --demo`."""

import numpy as np
import pandas as pd


def simulate_weekly_returns(universe, start, end="2026-11-27", seed=0):
    """Synthetic test data, used only with --demo to check the pipeline runs offline. Not used for any reported result."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="W-FRI")
    T = len(dates)
    groups = {t: g for t, (_, g) in universe.items()}

    crisis = np.ones(T)
    for a, b, mult in [("2008-09", "2009-06", 3.0), ("2011-08", "2011-12", 2.0),
                       ("2020-02", "2020-06", 3.0), ("2022-01", "2022-12", 1.8)]:
        crisis[(dates >= a) & (dates <= b)] = mult

    f_global = rng.standard_t(5, T) * 0.020 * crisis
    f_europe = rng.standard_t(5, T) * 0.012
    f_asia = rng.standard_t(5, T) * 0.012
    f_commod = rng.standard_t(5, T) * 0.012
    f_rates = rng.standard_t(5, T) * 0.010
    bonds_flip = (dates >= "2022-01") & (dates <= "2023-12")

    commodity_names = {"EWC", "EWA", "EWZ", "ECH", "EZA", "GLD"}
    asia_names = {"EWJ", "EWH", "EWS", "EWY", "EWT", "FXI"}
    rate_load = {"TLT": 1.6, "IEF": 1.0, "TIP": 0.8, "LQD": 0.7, "BWX": 0.6,
                 "EMB": 0.5, "HYG": 0.2, "GLD": 0.4}
    global_load_bonds = {"TLT": -0.4, "IEF": -0.3, "TIP": -0.1, "LQD": 0.15,
                         "HYG": 0.5, "EMB": 0.5, "BWX": 0.1, "GLD": 0.05}

    out = {}
    for t, g in groups.items():
        r = np.zeros(T)
        if g == "Bonds & gold":
            b = np.full(T, global_load_bonds[t])
            if t in {"TLT", "IEF", "TIP"}:
                b[bonds_flip] = 0.35  # bonds fall with stocks in 2022-23
            r += b * f_global + rate_load.get(t, 0) * f_rates
            idio = 0.006
        else:
            r += (1.2 if g == "Emerging" else 1.0) * f_global
            r += f_europe if g == "Europe developed" else 0
            r += f_asia if t in asia_names else 0
            idio = 0.015 if g == "Emerging" else 0.010
        if t in commodity_names:
            r += 0.8 * f_commod
        r += rng.standard_t(5, T) * idio
        out[t] = r
    return pd.DataFrame(out, index=dates)
