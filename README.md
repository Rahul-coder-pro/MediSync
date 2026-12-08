# 💊 MediSync: AI Medicine Supply Intelligence

Predicts medicine shortages, flags expiry waste, and recommends stock
transfers between healthcare facilities, before stock runs out.

## Problem
Medicines are often available in the healthcare system, just not visible or
well allocated. One facility runs out while another has surplus that expires.

## What it does
1. **Predictive Stockout Intelligence**: EWMA + trend demand forecast gives days-to-stockout and a risk level.
2. **Expiry Intelligence**: FEFO batch analysis estimates units that will expire before use.
3. **Smart Redistribution**: matches surplus facilities to shortage facilities, checking donor safety stock, distance, transit time and remaining shelf life.
4. **Procurement Planning**: order-up-to policy with safety stock, accounting for lead time and incoming transfers.
5. **Decision Intelligence**: plain-English explanation of why an alert occurred and what to do.

Transfers are proposals only. An authorised person approves them in the dashboard.

## Why explainable statistics instead of a black-box model
Hospital staff must be able to audit a decision. Every number can be traced to
a formula: EWMA demand, trend ratio, safety stock = z × σ × √lead time.

## Run it
```
pip install -r requirements.txt
python data_gen.py
streamlit run app.py
```

## Files
- `data_gen.py`: simulated facilities, medicines, 90 days of consumption, batch inventory
- `engine.py`: forecasting, expiry, redistribution, procurement, explanations
- `app.py`: Streamlit dashboard

## Limitations and future work
- Uses simulated data. A real deployment would connect to hospital inventory systems.
- Distance is straight-line (haversine). It could use real road routing.
- The forecast could be upgraded to gradient boosting or Prophet when more history is available.
- An LLM layer could rephrase the template explanations.