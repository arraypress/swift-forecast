"""Reference vectors from the original Chronos-3's `embed`, for the parity tests.

    python reference_vectors.py amazon/chronos-3-small out.json
"""
import json, sys
import numpy as np, torch
from chronos import Chronos3Pipeline

pipe = Chronos3Pipeline.from_pretrained(sys.argv[1], device_map="cpu", dtype=torch.float32)
rng = np.random.default_rng(5)
t = np.arange(400)
wave = np.round(50 + 20 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 3, 400), 3)
gaps = wave[:90].copy()
gaps[[3, 40, 41, 42]] = np.nan
inputs = [wave[None, :150], np.stack([wave[:101], np.round(wave[:101] * -3 + t[:101], 3)]), gaps[None], wave[None, :5]]
vectors, scales = pipe.embed([torch.tensor(x, dtype=torch.float32) for x in inputs])
together = [{"input": [[None if np.isnan(v) else float(v) for v in row] for row in x], "vectors": v.tolist(), "level": l.tolist(), "spread": s.tolist()}
            for x, v, (l, s) in zip(inputs, vectors, scales)]
json.dump({"together": together}, open(sys.argv[2], "w"))
print([tuple(v.shape) for v in vectors])
