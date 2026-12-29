"""Reference forecasts from the original Chronos-3 (chronos-forecasting), for the parity tests.

    python reference.py amazon/chronos-3-small out.json

Every case is run by the authors' own pipeline on the CPU in float32. The
series are made here from fixed formulas, so they carry nobody's data.
"""
import json, sys
import numpy as np, torch
from chronos import Chronos3Pipeline

model, out = sys.argv[1], sys.argv[2]
pipe = Chronos3Pipeline.from_pretrained(model, device_map="cpu", dtype=torch.float32)
rng = np.random.default_rng(7)

def clean(a): return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, "f8").ravel()]

t = np.arange(400)
season = 50 + 12 * np.sin(2 * np.pi * t / 24) + 0.03 * t + rng.normal(0, 2, 400)
counts = np.round(np.maximum(0, 6 + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 2, 400)))
total = np.cumsum(np.abs(rng.normal(3, 1, 90)))
gappy = season[:150].copy(); gappy[40:55] = np.nan; gappy[-3:] = np.nan
signed = rng.normal(0, 1, 200).cumsum()
price = 5 + np.sin(t / 9); price_next = 5 + np.sin(np.arange(400, 430) / 9)
sales = 100 - 9 * price + rng.normal(0, 1, 400)
days = np.array(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])[t % 7]
days_next = np.array(["mon", "tue", "wed", "thu", "fri", "sat", "holiday"])[np.arange(400, 430) % 7]
long = 20 + 4 * np.sin(2 * np.pi * np.arange(1500) / 48) + rng.normal(0, .5, 1500)

def one(x): return {"target": x.astype("f4")}
related = {"target": sales.astype("f4"), "past_covariates": {"day": days, "price": price.astype("f4"), "visits": counts.astype("f4")},
           "future_covariates": {"day": days_next, "price": price_next.astype("f4")}}
cases = {
  "plain": ([one(season)], dict(prediction_length=24, cross_learning=False, symmetric_averaging=False, context_upsampling=False)),
  "defaults": ([one(season)], dict(prediction_length=24)),
  "counts": ([one(counts)], dict(prediction_length=14)),
  "trend": ([one(total)], dict(prediction_length=12, trend_differencing=True)),
  "gaps": ([one(gappy)], dict(prediction_length=20)),
  "signed": ([one(signed)], dict(prediction_length=30, clip_nonnegative=False)),
  "together": ([one(season), one(counts), one(signed)], dict(prediction_length=10)),
  "apart": ([one(season), one(counts), one(signed)], dict(prediction_length=10, cross_learning=False)),
  "joint": ([{"target": np.stack([season, sales]).astype("f4")}], dict(prediction_length=16)),
  "related": ([related], dict(prediction_length=30)),
  "history": ([one(long)], dict(prediction_length=48, context_length=512)),
  "long": ([one(long)], dict(prediction_length=1100, cross_learning=False, symmetric_averaging=False)),
  "sum": ([one(season)], dict(prediction_length=24, aggregation="sum")),
  "max": ([one(season)], dict(prediction_length=24, aggregation="max", aggregation_indices=[3, 4, 5, 20])),
  "min": ([related], dict(prediction_length=30, aggregation="min")),
  "empty": ([one(np.full(40, np.nan))], dict(prediction_length=5)),
}
result = {"model": model, "quantiles": pipe.quantiles, "cases": {}}
for name, (inputs, options) in cases.items():
    f = pipe.predict(inputs, **options)
    def cov(d): return {k: (list(map(str, v)) if v.dtype.kind == "U" else clean(v)) for k, v in d.items()}
    result["cases"][name] = {
        "inputs": [{"targets": [clean(r) for r in np.atleast_2d(i["target"])], "past": cov(i.get("past_covariates", {})),
                    "future": cov(i.get("future_covariates", {}))} for i in inputs],
        "options": options, "forecast": [{"shape": list(x.shape), "values": clean(x)} for x in f]}
    print(name, [tuple(x.shape) for x in f], float(f[0].float().mean()))
json.dump(result, open(out, "w"))
