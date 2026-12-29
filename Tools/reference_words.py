"""Reference forecasts with statements, from the original Chronos-3, for the parity tests.

    python reference_words.py amazon/chronos-3-small out.json

The first run fetches the original's sentence model, Qwen/Qwen3-Embedding-0.6B.
"""
import dataclasses, json, sys
import numpy as np, pandas as pd, torch
from chronos import Chronos3Pipeline
from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement as S

model, out = sys.argv[1], sys.argv[2]
pipe = Chronos3Pipeline.from_pretrained(model, device_map="cpu", dtype=torch.float32)
rng = np.random.default_rng(11)
n, H = 150, 14
t = np.arange(n + H)
days = pd.date_range("2026-01-01", periods=n + H, freq="D")
units = np.round(80 + 25 * np.sin(2 * np.pi * t / 7) + .2 * t + rng.normal(0, 4, n + H), 3)
price = np.round(5 + np.sin(t / 9), 3)

closed = S("a temporary negative level shift, occurring at 4 steps into the forecast window, returning to the previous baseline 7 steps into the forecast window, with values at exactly 0 while it lasts.", "level_shift", episodes=((4, 6),), value_hints=(0.0,))
double = S("a lasting positive level shift, occurring at 5 steps into the forecast window, settling at a new baseline going forward, taking the series to about 2x its recent level, about 3 of the context range.", "level_shift", episodes=((5, 13),))
peak = S("a one-off positive shock, at 8 steps into the forecast window, a one-step impulse, with its extreme at about 4000.", "jump", episodes=((8, 9),), value_hints=(4000.0,))
slide = S("a falling drift in the mean, starting 0 steps into the forecast window, at a steady rate, arriving at about 40 by its end, ending around 13 steps into the forecast window.", "mean_trend", episodes=((0, 13),), value_hints=(40.0,))
weekly = S("a repeating cycle with a period of 7 steps, peaking 2 steps into the forecast window.", "seasonality", episodes=((-5, -5), (2, 2), (-2, -1)), period_steps=7, lows=(-2,))
clock = S("a repeating cycle with a period of 7 steps.", "seasonality", period_steps=7)
cap = S("values cannot go above 100.", "censor", ceiling=100.0, value_hints=(100.0,))
base = S("values cannot go below 90.", "censor", episodes=((3, 5),), floor=90.0)
priced = dataclasses.replace(slide, variate="price", value_hints=(3.0,))
cases = {
    "closed": [closed], "doubled": [double], "peak": [peak], "slide": [slide], "weekly": [weekly, dataclasses.replace(weekly)],
    "clock": [clock], "bounds": [cap, base], "several": [slide, closed, cap], "column": [priced, peak], "wave alone": [weekly],
}
levels = pipe.quantiles
result = {"model": model, "past": n, "steps": H, "units": units[:n].tolist(), "price": price.tolist(), "cases": {}}
df = pd.DataFrame({"item_id": "a", "timestamp": days[:n], "target": units[:n], "price": price[:n]})
future = pd.DataFrame({"item_id": "a", "timestamp": days[n:], "price": price[n:]})
for name, statements in cases.items():
    texts = ForecastTexts("D", H, 1, {"a": ItemTranslation(days[n - 1], tuple(statements))})
    r = pipe.predict_df(df, future, prediction_length=H, quantile_levels=levels, text=texts)
    result["cases"][name] = {
        "statements": [{**dataclasses.asdict(s), "episodes": [list(e) for e in s.episodes]} for s in statements],
        "forecast": r[[str(q) for q in levels]].to_numpy().T.ravel().tolist()}
    print(name, r.predictions.round(1).tolist())
# Two columns together, and two series of which one is told something.
visits = np.round(units * 3 + rng.normal(0, 8, n + H), 3)
pair = pd.DataFrame({"item_id": "a", "timestamp": days[:n], "units": units[:n], "visits": visits[:n]})
about = [dataclasses.replace(closed, variate="visits"), cap, dataclasses.replace(slide, variate="units")]
r = pipe.predict_df(pair, prediction_length=H, quantile_levels=levels, target=["units", "visits"],
                    text=ForecastTexts("D", H, 1, {"a": ItemTranslation(days[n - 1], tuple(about))}))
two = pd.concat([pd.DataFrame({"item_id": k, "timestamp": days[:n], "target": v[:n]}) for k, v in (("a", units), ("b", visits))])
s = pipe.predict_df(two, prediction_length=H, quantile_levels=levels, text=ForecastTexts("D", H, 1, {"a": ItemTranslation(days[n - 1], (closed,))}))
def flat(r, column, names):
    return [r[r[column] == k][[str(q) for q in levels]].to_numpy().T.ravel().tolist() for k in names]
result["visits"] = visits[:n].tolist()
result["pair"] = {"statements": [{**dataclasses.asdict(x), "episodes": [list(e) for e in x.episodes]} for x in about],
                  "forecasts": flat(r, "target_name", ["units", "visits"])}
result["mixed"] = {"statements": [{**dataclasses.asdict(closed), "episodes": [[4, 6]]}], "forecasts": flat(s, "item_id", ["a", "b"])}
json.dump(result, open(out, "w"))
