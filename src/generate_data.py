"""Run with Python 3.11+ from src/. No external packages required."""
import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent if BASE.name == "src" else BASE
SEED = 42
START = datetime(2026, 12, 1)  # Illustrative simulation clock only.


def simulate():
    rng = random.Random(SEED)
    moisture = 85.0
    for i in range(14 * 48):
        stamp = START + timedelta(minutes=30*i)
        temp = 24 + 5*math.sin(2*math.pi*(i/2-9)/24) + rng.gauss(0, 0.3)
        # No watering. Loss per half hour rises with temperature.
        if i:
            moisture = max(0, moisture - 0.06 - 0.004*(temp-24))
        reading = min(100, max(0, moisture + rng.gauss(0, 0.5)))
        yield stamp.isoformat(), round(temp, 3), round(reading, 3)


def main():
    rows = list(simulate())
    assert len(rows) == 672
    for i, (stamp, temp, value) in enumerate(rows):
        assert datetime.fromisoformat(stamp) == START + timedelta(minutes=i*30)
        assert math.isfinite(temp) and 0 <= value <= 100
    dest = ROOT / "data" / "simulated_data.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["timestamp", "temperature_c", "soil_moisture"])
        writer.writerows(rows)
    print("Synthetic data only. Soil moisture is an index (0-100).")
    print(f"Saved {len(rows)} samples to {dest}")
    print("First and last samples:", rows[0], rows[-1])


if __name__ == "__main__":
    main()
