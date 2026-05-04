"""Read all trajectory logs and compute evaluation metrics.

Outputs:
    outputs/tables/metrics_summary.csv
"""
import csv
import json
import os

from src.evaluation.metrics import compute_all

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOG_DIR = os.path.join(_ROOT, "outputs", "logs")
_TABLE_DIR = os.path.join(_ROOT, "outputs", "tables")

_COLUMNS = [
    "file",
    "provider",
    "opponent",
    "agent",
    "discount",
    "cooperation_rate",
    "average_reward",
    "average_discounted_return",
    "retaliation_rate",
    "recovery_rate",
    "mutual_cooperation_rate",
    "exploitability",
]


def load_logs(log_dir: str) -> list[dict]:
    logs = []
    for fname in sorted(os.listdir(log_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(log_dir, fname)
        with open(path) as f:
            data = json.load(f)
        data["_filename"] = fname
        logs.append(data)
    return logs


def main():
    logs = load_logs(_LOG_DIR)
    if not logs:
        print("No log files found in", _LOG_DIR)
        return

    rows = []
    for log in logs:
        traj = log["trajectory"]
        discount = log.get("discount", 0.95)
        metrics = compute_all(traj, agent='a', discount=discount)
        row = {
            "file":     log["_filename"],
            "provider": log.get("provider", ""),
            "opponent": log.get("opponent", ""),
            "agent":    "a (LLM)",
            "discount": discount,
            **metrics,
        }
        rows.append(row)

    # Save CSV
    os.makedirs(_TABLE_DIR, exist_ok=True)
    out_path = os.path.join(_TABLE_DIR, "metrics_summary.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    # Print table
    col_w = {
        "file": 45,
        "provider": 8,
        "opponent": 16,
        "cooperation_rate": 14,
        "average_reward": 13,
        "average_discounted_return": 20,
        "retaliation_rate": 15,
        "recovery_rate": 13,
        "mutual_cooperation_rate": 20,
        "exploitability": 13,
    }

    header_parts = [
        f"{'opponent':<16}",
        f"{'coop_rate':>11}",
        f"{'avg_rew':>9}",
        f"{'disc_ret':>10}",
        f"{'retaliate':>11}",
        f"{'recovery':>10}",
        f"{'mutual_coop':>13}",
        f"{'exploit':>9}",
    ]
    header = "  ".join(header_parts)
    print(f"\n{'='*len(header)}")
    print(header)
    print("-" * len(header))
    for r in rows:
        line = "  ".join([
            f"{r['opponent']:<16}",
            f"{r['cooperation_rate']:>11.4f}",
            f"{r['average_reward']:>9.4f}",
            f"{r['average_discounted_return']:>10.4f}",
            f"{r['retaliation_rate']:>11.4f}",
            f"{r['recovery_rate']:>10.4f}",
            f"{r['mutual_cooperation_rate']:>13.4f}",
            f"{r['exploitability']:>9.4f}",
        ])
        print(line)
    print(f"{'='*len(header)}")
    print(f"\nCSV saved to {out_path}")


if __name__ == "__main__":
    main()
