"""Stream paired local transmission and clinical draws for Figure S25."""

import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.optimize_current_preserving_strategies_20261103 import effect_for


def main():
    folder = ROOT / "outputs/core2026/02_sensitivity/mucosal_vaccines/bpze1_policy_20261107/transmission_followup/blocks"
    writer = csv.writer(sys.stdout)
    writer.writerow(["country", "particle", "clinical_draw", "horizon", "additional_dalys"])
    for country in ("England", "Brazil"):
        for particle in range(30):
            block = folder / f"local_{country}_{particle:03d}" / "components.npz"
            with np.load(block, allow_pickle=False) as components:
                ids = components["strategy_ids"].tolist()
                onward = ids.index("b050_a000_d03_point")
                acquisition = ids.index("b050_a100_d03_point")
                for horizon in (20, 30):
                    effect = effect_for(components, horizon, "reported_uniform", "included_base")
                    values = effect[:, onward] - effect[:, acquisition]
                    assert values.shape == (50,) and np.isfinite(values).all()
                    writer.writerows((country, particle, i, horizon, v) for i, v in enumerate(values))


if __name__ == "__main__":
    main()
