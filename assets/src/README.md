# Banner source

Regenerates `../banner-dark.svg`, `../banner-light.svg`, `../footer-dark.svg`
and `../footer-light.svg` from scratch. Text is rendered to real glyph
outlines (HarfBuzz + fontTools), so the SVGs need no installed fonts to
display correctly anywhere.

```bash
npm install
python3 make_banner.py ..
python3 make_footer.py ..
```

`FONTSOURCE_DIR` defaults to `./node_modules/@fontsource`.

The verdict ring's gold/red split, the balance bar, and the two ROC-AUC
numbers in the lanes are all real, logged values (class split from
`src/features/handlingimbalance.py`'s MLflow run, ROC-AUC from
`mlruns/.../metrics/roc_auc`). Edit `LEGIT_PCT` / `FRAUD_PCT` /
`IMBALANCE_RATIO` / `RF_AUC` / `LGBM_AUC` at the top of `make_banner.py` if
you retrain and the numbers change.
