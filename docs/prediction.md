# Retrospective prediction comparisons

Run from the repository root with pandas installed.

```sh
python scripts/prediction_diagnostics.py
```

The script recreates `build/tables/prediction_accuracy.csv` and `build/tables/tableS38.csv`. It starts from the 1,250 saved native reporting intervals of the nine adopted fits and the observed and modelled counts in the source age groups. The two [source files for cases](../outputs/core2026/current_model_accuracy_20261103/period_predictions.csv.gz) and [ages](../outputs/core2026/current_preserving_submission_tables_20261103/S1_fit_age_composition_predictions.csv) contain aggregate counts.

`prediction_accuracy.csv` reports the sum of absolute interval errors divided by observed cases (WAPE), the later predicted-to-observed total ratio, and the total variation distance between later age distributions (corresponding to Tables S37 and S44). A missing later comparison is displayed as NA. Table S38 compares the model with three seasonal benchmarks in the eight settings with uniform native-frequency holdout observations (excluding England's mixed annual-to-quarterly training series). Each forecast uses the previous year's value or the mean or median across the last three training years for the same calendar month, Japanese reporting week, or United States annual total. All four forecasts use identical evaluation intervals. These later data had been seen during model development.

To compare the benchmark output with the displayed Table S38 cells, run

```sh
diff source_data/tables/tableS38.csv build/tables/tableS38.csv
```
