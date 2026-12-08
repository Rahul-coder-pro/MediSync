import pandas as pd
import numpy as np
from datetime import date, timedelta

np.random.seed(42)
TODAY = date(2026,12,7)

facilities = pd.DataFrame({
    "facility": ["Facility A", "Facility B", "Facility C", "Facility D"],
    "city": ["Kolkata Central", "Salt Lake", "Howrah", "Barasat"],
    "lat": [22.57, 22.58, 22.59, 22.72],
    "lon": [88.36, 88.41, 88.31, 88.48],
})

medicines = pd.DataFrame({
    "medicine": ["Medicine X", "Medicine Y", "Medicine Z", "Paracetamol", "Insulin"],
    "base_daily_use": [6, 5, 8, 20, 4],
    "shelf_life_days": [365, 300, 400, 500, 120],
    "lead_time_days": [5, 4, 7, 3, 6],
    "critical": [True, False, False, False, True],
})

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def make_consumption(days=90):
    rows = []
    for f in facilities.facility:
        f_scale = np.random.uniform(0.6, 1.5)
        for _, m in medicines.iterrows():
            for d in range(days, 0, -1):
                day = TODAY - timedelta(days=d)
                weekday_effect = 0.8 if day.weekday() >= 5 else 1.0
                trend = 1 + (days - d) / days * np.random.uniform(-0.1, 0.3)
                mean = m.base_daily_use * f_scale * weekday_effect * trend
                rows.append((day, f, m.medicine, max(0, int(np.random.poisson(mean)))))
    return pd.DataFrame(rows, columns=["date", "facility", "medicine", "units_used"])

def make_inventory():
    # Hand-set to mirror the problem statement's example
    rows = []
    preset = {
        ("Facility A", "Medicine X"): [(5, 200)],        # about to run out
        ("Facility B", "Medicine X"): [(60, 10), (40, 150)],  # surplus, some near expiry
        ("Facility C", "Medicine X"): [(70, 180)],
        ("Facility D", "Medicine X"): [(60, 90)],
        ("Facility A", "Medicine Y"): [(80, 15)],
        ("Facility B", "Medicine Y"): [(10, 200)],
        ("Facility C", "Medicine Y"): [(15, 150)],
        ("Facility D", "Medicine Y"): [(60, 100)],
        ("Facility A", "Medicine Z"): [(20, 220)],
        ("Facility B", "Medicine Z"): [(15, 180)],
        ("Facility C", "Medicine Z"): [(150, 9), (120, 200)],
        ("Facility D", "Medicine Z"): [(90, 160)],
    }
    for (f, m), batches in preset.items():
        for i, (qty, days_to_expiry) in enumerate(batches):
            if qty > 0:
                rows.append((f, m, f"{m[-1]}{f[-1]}-B{i+1}", qty, TODAY + timedelta(days=days_to_expiry)))
    # random stock for remaining medicines
    for f in facilities.facility:
        for m in ["Paracetamol", "Insulin"]:
            rows.append((f, m, f"{m[:3]}{f[-1]}-B1", int(np.random.randint(30, 400)),
                         TODAY + timedelta(days=int(np.random.randint(15, 200)))))
    return pd.DataFrame(rows, columns=["facility", "medicine", "batch", "quantity", "expiry_date"])

consumption = make_consumption()
inventory = make_inventory()

if __name__ == "__main__":
    consumption.to_csv("consumption.csv", index=False)
    inventory.to_csv("inventory.csv", index=False)
    facilities.to_csv("facilities.csv", index=False)
    medicines.to_csv("medicines.csv", index=False)
    print(consumption.head(), "\n", inventory.head(10))
