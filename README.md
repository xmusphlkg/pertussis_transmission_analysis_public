# Pertussis vaccination in nine settings

Reproduction materials for *Indirect infant protection and economic thresholds for adolescent intranasal pertussis vaccination across transmission mechanisms: a modeling study*.

The study compares maternal and adolescent vaccination programs in Australia, England, Sweden, Japan, New Zealand, China, Brazil, Thailand, and the United States. The model evaluates infant outcomes and the delivered cost per intranasal dose at which a program reaches the value of the best standard program.

## Start here

Use Python 3.13.5 for the transmission and economic analyses. Run the commands from the repository root. The first example reproduces Supplementary Table S38 and the retrospective prediction accuracy summary from the observed and fitted surveillance counts.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prediction_diagnostics.py
diff source_data/tables/tableS38.csv build/tables/tableS38.csv
```

The figures use R 4.5.0. The figure guide gives package versions, installation commands, and links for each figure and table. [Figure and table guide](docs/displays.md)

| Reproduction task | Starting point |
| --- | --- |
| Inspect model assumptions and equations S1–S50 | [Equations](docs/equations.md) · [Configuration](config/) |
| Check the nine fitted models and run the standard and intranasal program simulations | [Model instructions](docs/model.md) |
| Recalculate the clinical input, mechanism comparisons, price ceilings, and sensitivity analyses | [Intervention and economics instructions](docs/analyses.md) |
| Rebuild ten infant and program results tables from saved model outputs | [Result extraction and checksums](docs/results.md) |
| Recalculate retrospective predictions and seasonal benchmarks | [Prediction comparisons](docs/prediction.md) |
| Render the four main figures and 25 supplementary figures, or find the data for Tables 1–2 and S1–S84 | [Figure and table guide](docs/displays.md) · [Table index](source_data/tables/index.csv) |
| Trace demographic, surveillance, clinical, and costing inputs to their sources | [Data sources and reuse](docs/data-sources.md) |

To reproduce the monthly age-accounting check (Table S6) and the infant mortality sensitivity analysis (Table S66), run:

```sh
python -m scripts.check_appendix_age_and_mortality age
python -m scripts.check_appendix_age_and_mortality mortality
```

The release provides the nine adopted fits, 18 alternative full-parameter recovery fits, standard program projections, selected intranasal trajectories, United States auxiliary sensitivity outputs (Tables S12, S36, S39, S41, S43, S48, and S75), maternal clinical-window denominator sensitivity outputs (Tables S32–S33), weak/near-zero efficacy sensitivity outputs (`outputs/core2026/02_sensitivity/mucosal_vaccines/weak_effect_sensitivity_20261129/`, Table S55), and the summaries used in the article. A full run generates all 2,074 intranasal product trajectories and 122 zero-effect controls. The clinical input was derived from the public, de-identified participant-level AUC measurements in Hill and colleagues (2026). The repository includes the group estimates and extraction code. Obtain the original observations from the publisher to repeat that analysis. [Trial data and attribution](docs/data-sources.md)
