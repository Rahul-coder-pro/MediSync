import math
import pandas as pd
import numpy as np
from datetime import date
from data_gen import consumption, inventory, facilities, medicines, TODAY, haversine

# ---------- 1. DEMAND FORECAST ----------
def forecast_daily_demand():
    """
    For each facility+medicine, forecast average daily demand using:
      - exponentially weighted average of recent usage (recent days matter more)
      - a trend factor (last 14 days vs the 14 days before)
    """
    rows = []
    for (fac, med), g in consumption.groupby(["facility", "medicine"]):
        g = g.sort_values("date")
        usage = g["units_used"].values

        ewma = pd.Series(usage).ewm(span=14).mean().iloc[-1]

        last14 = usage[-14:].mean()
        prev14 = usage[-28:-14].mean()
        trend = last14 / prev14 if prev14 > 0 else 1.0
        trend = float(np.clip(trend, 0.8, 1.3))   # avoid wild swings

        forecast = ewma * trend
        rows.append((fac, med, round(forecast, 2), round(trend, 2),
                     round(usage.std(), 2)))
    return pd.DataFrame(rows, columns=["facility", "medicine",
                                       "daily_forecast", "trend", "demand_std"])

# ---------- 2. STOCKOUT RISK ----------
def stockout_risk():
    fc = forecast_daily_demand()
    stock = (inventory.groupby(["facility", "medicine"])["quantity"]
             .sum().reset_index().rename(columns={"quantity": "stock"}))

    df = fc.merge(stock, on=["facility", "medicine"], how="left").fillna({"stock": 0})
    df = df.merge(medicines[["medicine", "lead_time_days", "critical"]], on="medicine")

    df["days_to_stockout"] = (df["stock"] / df["daily_forecast"]).round(1)
    df["stockout_date"] = df["days_to_stockout"].apply(
        lambda d: TODAY + pd.Timedelta(days=int(d)))

    def level(r):
        d, lt = r["days_to_stockout"], r["lead_time_days"]
        if d <= lt:         return "CRITICAL"   # runs out before a new order can arrive
        if d <= lt + 5:     return "HIGH"
        if d <= 21:         return "MEDIUM"
        return "LOW"
    df["risk"] = df.apply(level, axis=1)

    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    df = df.sort_values(by="risk", key=lambda s: s.map(order))
    return df.reset_index(drop=True)

# ---------- 3. EXPIRY INTELLIGENCE ----------
def expiry_risk():
    """
    Uses FEFO (First-Expiry-First-Out): the oldest batch is consumed first.
    For each batch, estimate how many units can be used before it expires.
    The rest is 'at risk' of being wasted.
    """
    fc = forecast_daily_demand().set_index(["facility", "medicine"])["daily_forecast"]
    rows = []
    for (fac, med), g in inventory.groupby(["facility", "medicine"]):
        rate = fc.loc[(fac, med)]
        used_so_far = 0.0
        for _, b in g.sort_values("expiry_date").iterrows():
            days_left = (b["expiry_date"] - TODAY).days
            can_use = max(0.0, rate * days_left - used_so_far)
            used = min(b["quantity"], can_use)
            at_risk = int(round(b["quantity"] - used))
            used_so_far += used

            if at_risk > 0 and days_left <= 30:
                action = "URGENT: transfer out or prioritise use"
            elif at_risk > 0:
                action = "Plan a transfer or usage push"
            elif days_left <= 30:
                action = "Monitor: dispense first (FEFO)"
            else:
                action = "OK"

            rows.append((fac, med, b["batch"], int(b["quantity"]), b["expiry_date"],
                         days_left, round(rate, 2), int(round(used)), at_risk, action))

    cols = ["facility", "medicine", "batch", "quantity", "expiry_date",
            "days_to_expiry", "daily_forecast", "usable_before_expiry",
            "at_risk_units", "action"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["at_risk_units", "days_to_expiry"],
                          ascending=[False, True]).reset_index(drop=True)

# ---------- 4. SMART REDISTRIBUTION ----------
def redistribution_plan(max_km=50, km_per_day=25):
    """
    Match facilities with surplus to facilities facing CRITICAL/HIGH shortage.
    Constraints:
      - donor keeps (lead time + 7 days) of its own stock
      - receiver is topped up to (lead time + 10 days) of cover
      - donors within max_km only; transit time grows with distance
      - transferred batch must still be usable by the receiver after transit
      - donors with expiring stock are preferred, then the nearest donor
    """
    risk = stockout_risk()
    exp = expiry_risk()
    loc = facilities.set_index("facility")

    risk["keep"] = risk["daily_forecast"] * (risk["lead_time_days"] + 7)
    risk["surplus"] = np.floor((risk["stock"] - risk["keep"]).clip(lower=0)).astype(int)
    risk["need"] = (risk["daily_forecast"] * (risk["lead_time_days"] + 10)
                    - risk["stock"]).clip(lower=0).apply(math.ceil)

    receivers = risk[risk["risk"].isin(["CRITICAL", "HIGH"]) & (risk["need"] > 0)]
    receivers = receivers.sort_values("days_to_stockout")

    donor_rows = risk[(~risk["risk"].isin(["CRITICAL", "HIGH"])) & (risk["surplus"] > 0)]
    surplus = {(r["facility"], r["medicine"]): int(r["surplus"]) for _, r in donor_rows.iterrows()}

    batch_left = dict(zip(inventory["batch"], inventory["quantity"]))
    batch_risk = dict(zip(exp["batch"], exp["at_risk_units"]))
    donor_risk = exp.groupby(["facility", "medicine"])["at_risk_units"].sum().to_dict()

    transfers = []
    for _, r in receivers.iterrows():
        need = int(r["need"])
        med, recv = r["medicine"], r["facility"]

        cands = []
        for (don, dmed), sur in surplus.items():
            if dmed != med or sur <= 0 or don == recv:
                continue
            dist = haversine(loc.loc[don, "lat"], loc.loc[don, "lon"],
                             loc.loc[recv, "lat"], loc.loc[recv, "lon"])
            if dist <= max_km:
                cands.append((don, dist, donor_risk.get((don, med), 0)))
        cands.sort(key=lambda c: (-c[2], c[1]))

        for don, dist, _ in cands:
            if need <= 0:
                break
            transit = 1 + int(dist // km_per_day)
            batches = inventory[(inventory["facility"] == don) &
                                (inventory["medicine"] == med)].sort_values("expiry_date")
            for _, b in batches.iterrows():
                if need <= 0 or surplus[(don, med)] <= 0:
                    break
                left = batch_left[b["batch"]]
                days_after_transit = (b["expiry_date"] - TODAY).days - transit
                if left <= 0 or days_after_transit <= 0:
                    continue
                receiver_can_use = int(r["daily_forecast"] * days_after_transit)
                qty = min(need, surplus[(don, med)], int(left), receiver_can_use)
                if qty <= 0:
                    continue

                saved = int(min(qty, batch_risk.get(b["batch"], 0)))
                batch_risk[b["batch"]] = batch_risk.get(b["batch"], 0) - saved

                transfers.append({
                
                    "medicine": med, "from": don, "to": recv, "quantity": qty,
                    "batch": b["batch"], "batch_expiry": b["expiry_date"],
                    "distance_km": round(dist, 1), "transit_days": transit,
                    "receiver_days_to_stockout": r["days_to_stockout"],
                    "receiver_risk": r["risk"],
                    "units_saved_from_expiry": saved,
                })
                need -= qty
                surplus[(don, med)] -= qty
                batch_left[b["batch"]] -= qty

    cols = ["medicine", "from", "to", "quantity", "batch", "batch_expiry",
            "distance_km", "transit_days", "receiver_days_to_stockout",
            "receiver_risk", "units_saved_from_expiry"]
    return pd.DataFrame(transfers, columns=cols)

# ---------- 5. PROCUREMENT PLANNING ----------
def procurement_plan(review_days=14, z=1.65):
    """
    Order-up-to policy:
      target = forecast * (lead_time + review_days) + safety_stock
      safety_stock = z * demand_std * sqrt(lead_time)    (z=1.65 ~ 95% service level)
    Stock that is already incoming via transfers is counted first,
    so we only order what redistribution can't cover.
    """
    risk = stockout_risk()
    transfers = redistribution_plan()
    incoming = transfers.groupby(["to", "medicine"])["quantity"].sum().to_dict()
    outgoing = transfers.groupby(["from", "medicine"])["quantity"].sum().to_dict()

    exp = expiry_risk()
    expiring = exp[exp["days_to_expiry"] <= 30].groupby(
        ["facility", "medicine"])["at_risk_units"].sum().to_dict()

    rows = []
    for _, r in risk.iterrows():
        key = (r["facility"], r["medicine"])
        lt = r["lead_time_days"]
        safety = z * r["demand_std"] * math.sqrt(lt)
        target = r["daily_forecast"] * (lt + review_days) + safety

        # expiring units that won't be used shouldn't count as real stock
        usable_stock = r["stock"] - expiring.get(key, 0)
        position = usable_stock + incoming.get(key, 0) - outgoing.get(key, 0)
        order_qty = max(0, math.ceil(target - position))

        order_by = TODAY + pd.Timedelta(days=max(0, int(r["days_to_stockout"] - lt)))
        urgent = r["days_to_stockout"] <= lt

        if order_qty == 0:
            priority = "NO ORDER"
        elif urgent:
            priority = "EMERGENCY"
        elif r["days_to_stockout"] <= lt + 5:
            priority = "HIGH"
        else:
            priority = "ROUTINE"

        rows.append((r["facility"], r["medicine"], round(r["daily_forecast"], 1),
                     int(r["stock"]), incoming.get(key, 0), outgoing.get(key, 0),
                     round(safety), round(target), order_qty, lt,
                     order_by, priority))

    cols = ["facility", "medicine", "daily_forecast", "stock", "incoming_transfer",
            "outgoing_transfer", "safety_stock", "target_level", "order_qty",
            "lead_time", "order_by", "priority"]
    df = pd.DataFrame(rows, columns=cols)
    p = {"EMERGENCY": 0, "HIGH": 1, "ROUTINE": 2, "NO ORDER": 3}
    return df.sort_values(by="priority", key=lambda s: s.map(p)).reset_index(drop=True)

# ---------- 6. AI DECISION INTELLIGENCE (explanations) ----------
def explain_alert(facility, medicine):
    risk = stockout_risk()
    r = risk[(risk["facility"] == facility) & (risk["medicine"] == medicine)].iloc[0]
    transfers = redistribution_plan()
    proc = procurement_plan()
    p = proc[(proc["facility"] == facility) & (proc["medicine"] == medicine)].iloc[0]

    lines = []

    # WHY
    why = (f"{facility} holds {int(r['stock'])} units of {medicine} and is forecast to use "
           f"{r['daily_forecast']:.1f} units/day, so stock runs out in "
           f"{r['days_to_stockout']} days (around {r['stockout_date']}).")
    if r["trend"] > 1.05:
        why += f" Demand is rising ({(r['trend']-1)*100:.0f}% above the previous fortnight)."
    elif r["trend"] < 0.95:
        why += f" Demand is falling ({(1-r['trend'])*100:.0f}% below the previous fortnight)."
    lines.append(("Why this alert", why))

    # RISK
    if r["days_to_stockout"] <= r["lead_time_days"]:
        lines.append(("Risk level",
            f"{r['risk']}: stock will run out BEFORE a new order can arrive "
            f"(lead time is {r['lead_time_days']} days). Ordering alone cannot prevent a stockout."))
    else:
        lines.append(("Risk level",
            f"{r['risk']}: {r['days_to_stockout']} days of cover against a "
            f"{r['lead_time_days']}-day replenishment lead time."))
    if r["critical"]:
        lines.append(("Clinical priority", f"{medicine} is classed as a critical medicine."))

    # ACTION: incoming transfers
    t_in = transfers[(transfers["to"] == facility) & (transfers["medicine"] == medicine)]
    if len(t_in):
        parts = [f"{int(t.quantity)} units from {t['from']} ({t.distance_km} km, "
                 f"{t.transit_days} day transit, batch {t.batch})" for _, t in t_in.iterrows()]
        saved = int(t_in["units_saved_from_expiry"].sum())
        txt = "Recommended transfer: " + "; ".join(parts) + "."
        if saved > 0:
            txt += f" This also rescues {saved} units that would otherwise expire unused."
        lines.append(("Recommended redistribution", txt))

    # ACTION: outgoing transfers
    t_out = transfers[(transfers["from"] == facility) & (transfers["medicine"] == medicine)]
    if len(t_out):
        parts = [f"{int(t.quantity)} units to {t['to']}" for _, t in t_out.iterrows()]
        lines.append(("Surplus donor",
            f"{facility} can safely share stock: " + ", ".join(parts) +
            ". It keeps enough cover for its own demand."))

    # ACTION: procurement
    if p["order_qty"] > 0:
        lines.append(("Recommended procurement",
            f"Order {int(p['order_qty'])} units by {p['order_by']} "
            f"(priority: {p['priority']}). Target level is {int(p['target_level'])} units, "
            f"including {int(p['safety_stock'])} units of safety stock."))
    else:
        lines.append(("Recommended procurement", "No order needed at this time."))

    return lines

def impact_summary():
    risk = stockout_risk()
    transfers = redistribution_plan()
    exp = expiry_risk()
    return {
        "critical_alerts": int((risk["risk"] == "CRITICAL").sum()),
        "high_alerts": int((risk["risk"] == "HIGH").sum()),
        "transfers": len(transfers),
        "units_moved": int(transfers["quantity"].sum()),
        "units_saved_from_expiry": int(transfers["units_saved_from_expiry"].sum()),
        "units_at_risk_total": int(exp["at_risk_units"].sum()),
    }

if __name__ == "__main__":
    for title, text in explain_alert("Facility A", "Medicine X"):
        print(f"[{title}] {text}\n")
    print(impact_summary())