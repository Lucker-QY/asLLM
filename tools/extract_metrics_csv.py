#!/usr/bin/env python3
"""
Extract key metrics from a JL-GAT METRICS.jsonl into a clean CSV.

Usage:
  python tools/extract_metrics_csv.py <jsonl_path> [--source sumo_eval]
"""
import argparse
import csv
import json
import statistics
import sys


SCENARIO_COLS = [
    "algorithm",
    "roadnet_name",
    "scenario_id",
    "weather_type",
    "weather_intensity",
    "ped_enabled",
    "ped_flow_level",
    "ped_flow_period",
    "seed",
    "source",
    "episode",
]

MAIN_COLS = [
    "travel_time",
    "max_single_wait",
    "ped_wait_mean",
    "ped_wait_max",
    "wait_gini",
    "single_wait_over_threshold_rate",
    "throughput",
    "queue_avg",
]

EXT_COLS = [
    "fairness_jain",
    "ped_fairness_jain",
    "throughput_rate",
    "ped_queue_mean",
    "rewards",
    "gate_alpha_mean",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl")
    parser.add_argument("--source", default="sumo_eval")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out = args.out or args.jsonl.replace(
        ".jsonl", f"_{args.source}_summary.csv")
    records = []

    with open(args.jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("source") != args.source:
                continue
            metrics = record.get("metrics", {})
            row = {}
            for col in SCENARIO_COLS:
                if col == "source":
                    row[col] = record.get("source", "")
                elif col == "episode":
                    row[col] = record.get("step", "")
                else:
                    row[col] = record.get(col, "")
            for col in MAIN_COLS + EXT_COLS:
                row[col] = metrics.get(col, record.get(col, ""))
            records.append(row)

    if not records:
        print(f"No records for source='{args.source}'", file=sys.stderr)
        sys.exit(1)

    fieldnames = SCENARIO_COLS + MAIN_COLS + EXT_COLS
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    def vals(col):
        return [r[col] for r in records if isinstance(r.get(col), (int, float))]

    print(f"Written {len(records)} rows -> {out}")
    print(f"\n{'Metric':<35} {'mean':>10} {'min':>10} {'max':>10}")
    print("-" * 67)
    for col in MAIN_COLS:
        values = vals(col)
        if values:
            print(
                f"{col:<35} {statistics.mean(values):>10.3f} "
                f"{min(values):>10.3f} {max(values):>10.3f}"
            )


if __name__ == "__main__":
    main()
