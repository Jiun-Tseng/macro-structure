# macro-structure

Applies two PCA tools from statistical genetics to global macro markets:

1. **Ancestry maps.** For each calendar year, a PC1-vs-PC2 map of 30 ETFs
   (22 country stock funds, plus Treasuries, TIPS, credit, EM bonds, intl
   bonds and gold). Assets that sit close together move together, the way
   people with shared ancestry cluster on a genetic PCA map.
2. **How many PCs are real.** A rolling 104-week correlation PCA that counts
   how many eigenvalues beat noise, using two tests: the Marchenko-Pastur
   edge (the market-data cousin of the Tracy-Widom test in Patterson, Price &
   Reich 2006) and a shuffle (permutation) test. It also tracks PC1's share
   of the variance and long Treasuries' loading on PC1, which shows whether
   bonds hedge stocks. PC1's share is also shown on a 52-week window, which
   reacts faster and starts in April 2009, so the 2008 crash is visible.

Data: weekly (Friday close) total-return prices from Yahoo Finance, April 2008
to today.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python macro_structure_pca.py --demo   # simulated data, no internet
python macro_structure_pca.py          # real data
```

The first real run downloads prices and caches them in `prices_cache.csv`.
Delete that file to refresh the data. Real-data results go to `output/`.
Demo results go to `output_demo/` (same file names), so a demo run never
overwrites the real charts.

| File | What it is |
|---|---|
| `step2_ancestry_maps.png` | One PC1/PC2 map per selected year |
| `step2_loadings_by_year.csv` | Every asset's loadings behind those maps |
| `step3_real_forces.png` | Rolling PC1 share, number of real PCs, TLT on PC1 |
| `step3_rolling_pca.csv` | The rolling numbers, one row per week. 2009 rows only have `pc1_share_52w` |

Options: `--window 104` (main rolling window in weeks; the 52-week PC1 line
is fixed) and
`--years 2008,2011,2014,2018,2020,2022` (years to map).
