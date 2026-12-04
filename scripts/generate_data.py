"""Generate the synthetic cloud-node telemetry dataset (data/compute_capacity.csv).

The data-generating process is deliberately simple and documented, so results can be
explained and reproduced:

    cpu      ~ Normal(52, 18)                      clipped to [5, 99.5]
    memory   ~ Normal(57.5, 16)                    clipped to [10, 99]
    rps      ~ LogNormal(log 127, 0.85)            clipped to [5, 1400]
    queue    ~ Poisson(0.3 + 0.035 * cpu)          clipped to [0, 20]
    latency  = 15 + 0.35 * cpu + 0.05 * rps + LogNormal(log 12, 0.5), clipped to [10, 250]
    uptime   ~ Uniform{2, ..., 2160}

    saturation_risk_score = 0.0035 * cpu + 0.0025 * memory + 0.0005 * latency
                            + 0.0043 * queue + Normal(0, 0.029), clipped to [0, 1]

The target is linear in the features plus Gaussian noise, and request rate and uptime
have no direct effect. A linear model is therefore close to optimal, which is why the
XGBoost candidate does not pass the 1% promotion gate.

Usage:
    python scripts/generate_data.py            # rewrite data/compute_capacity.csv
    python scripts/generate_data.py --check    # fail if the committed file differs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "compute_capacity.csv"
SEED = 42
N_ROWS = 1500

COEFFICIENTS = {
    "cpu_utilization_pct": 0.0035,
    "memory_utilization_pct": 0.0025,
    "p99_latency_ms": 0.0005,
    "queue_depth": 0.0043,
}
NOISE_STD = 0.029


def generate(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cpu = np.clip(rng.normal(52.0, 18.0, n_rows), 5.0, 99.5)
    memory = np.clip(rng.normal(57.5, 16.0, n_rows), 10.0, 99.0)
    rps = np.clip(rng.lognormal(np.log(127.0), 0.85, n_rows), 5.0, 1400.0)
    queue = np.clip(rng.poisson(0.3 + 0.035 * cpu), 0, 20)
    latency = np.clip(
        15.0 + 0.35 * cpu + 0.05 * rps + rng.lognormal(np.log(12.0), 0.5, n_rows),
        10.0,
        250.0,
    )
    uptime = rng.integers(2, 2161, n_rows)

    df = pd.DataFrame(
        {
            "cpu_utilization_pct": np.round(cpu, 2),
            "memory_utilization_pct": np.round(memory, 2),
            "request_rate_rps": np.round(rps, 2),
            "p99_latency_ms": np.round(latency, 2),
            "queue_depth": queue.astype(int),
            "uptime_hours": uptime.astype(int),
        }
    )
    signal = sum(weight * df[name] for name, weight in COEFFICIENTS.items())
    noise = rng.normal(0.0, NOISE_STD, n_rows)
    df["saturation_risk_score"] = np.round(np.clip(signal + noise, 0.0, 1.0), 4)
    return df


def to_csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the synthetic telemetry dataset.")
    parser.add_argument("--check", action="store_true", help="verify the committed CSV")
    args = parser.parse_args()

    expected = to_csv_text(generate())
    if args.check:
        actual = OUTPUT.read_text(encoding="utf-8").replace("\r\n", "\n")
        if actual != expected:
            print(f"{OUTPUT} differs from the generator output.", file=sys.stderr)
            return 1
        print(f"{OUTPUT} matches the generator output.")
        return 0

    OUTPUT.write_text(expected, encoding="utf-8", newline="")
    print(f"Wrote {N_ROWS} rows to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
