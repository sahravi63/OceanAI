"""Generate the synthetic ship-spares catalogue CSV (seeded => reproducible)."""
import csv
import random
import sys
from pathlib import Path

rng = random.Random(2026)

EQUIPMENT = {
    "Main Engine": [("Fuel injection valve nozzle", 410, 980), ("Exhaust valve spindle", 2600, 5200), ("Cylinder liner O-ring kit", 140, 320),
                    ("Piston ring set", 1800, 3600), ("Starting air valve", 1500, 2900)],
    "Auxiliary Engine": [("Turbocharger cartridge", 6800, 12500), ("Lube oil filter element", 35, 90), ("Fuel pump plunger and barrel", 620, 1350),
                         ("Thermostat element", 95, 210)],
    "Fuel Oil Purifier": [("Bowl gasket set", 180, 420), ("Paring disc", 750, 1600), ("Vertical shaft bearing", 260, 590)],
    "Main Air Compressor": [("Suction and delivery valve kit", 380, 860), ("Piston rings 1st stage", 150, 330), ("Unloader solenoid valve", 290, 640)],
    "Auxiliary Boiler": [("Burner nozzle", 210, 470), ("Flame scanner", 880, 1750), ("Water level gauge glass", 60, 140)],
    "Steering Gear": [("Hydraulic pump seal kit", 330, 720), ("Rudder angle transmitter", 1450, 2800)],
    "Fresh Water Generator": [("Plate heat exchanger gasket", 120, 260), ("Ejector pump impeller", 540, 1100)],
    "Ballast Pump": [("Mechanical seal", 640, 1300), ("Impeller bronze", 1100, 2300)],
    "Oily Water Separator": [("15 ppm bilge alarm sensor", 980, 1900), ("Coalescer filter cartridge", 210, 450)],
}
MAKERS = {"Main Engine": "MAN B&W", "Auxiliary Engine": "Yanmar", "Fuel Oil Purifier": "Alfa Laval", "Main Air Compressor": "Sperre",
          "Auxiliary Boiler": "Aalborg", "Steering Gear": "Rolls-Royce", "Fresh Water Generator": "Alfa Laval",
          "Ballast Pump": "Shinko", "Oily Water Separator": "RWO"}
HAZMAT = {"Flame scanner": "N", "15 ppm bilge alarm sensor": "N"}
CRITICAL = {"Fuel injection valve nozzle", "Exhaust valve spindle", "Starting air valve", "Turbocharger cartridge", "Hydraulic pump seal kit",
            "Flame scanner", "Mechanical seal", "15 ppm bilge alarm sensor"}

rows = []
n = 100
for eq, parts in EQUIPMENT.items():
    for desc, lo, hi in parts:
        for supplier in ("Oceanic Marine Supply", "Harbourline Parts"):
            if rng.random() < 0.35 and len(rows) > 3:
                continue  # not every supplier stocks every part
            n += rng.randint(3, 17)
            prefix = "".join(w[0] for w in eq.split())[:3].upper()
            price = round(rng.uniform(lo, hi) * (1.0 if supplier.startswith("Oceanic") else 0.93), 2)
            rows.append({
                "part_no": f"{prefix}-{n:04d}",
                "description": desc,
                "equipment": eq,
                "maker": MAKERS[eq],
                "supplier": supplier,
                "unit_price_usd": f"{price:.2f}",
                "min_order_qty": rng.choice([1, 1, 1, 2, 4, 6]) if price < 500 else 1,
                "lead_time_days": rng.choice([7, 10, 14, 21, 28, 35, 42]) if price > 300 else rng.choice([3, 5, 7, 10]),
                "stock_qty": rng.choice([0, 0, 1, 2, 3, 5, 8, 12, 20]),
                "hazmat": "Y" if ("nozzle" in desc.lower() or "filter" in desc.lower() or "seal kit" in desc.lower()) and desc not in HAZMAT else "N",
                "critical_spare": "Y" if desc in CRITICAL else "N",
            })

out = Path(sys.argv[1] if len(sys.argv) > 1 else "spares_catalogue.csv")
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows -> {out}")
