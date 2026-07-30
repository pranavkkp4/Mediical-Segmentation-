"""Measure forward-pass and MC-dropout timing; save results/timing.json."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from models import build, enable_mc_dropout
from paths import DATASET_PATH, RESULTS_DIR, ensure_dirs

torch.set_num_threads(2)
RES = RESULTS_DIR
ensure_dirs()
d = np.load(DATASET_PATH)
images = d["images"]
m = build("attn", base=12, p_drop=0.1)
m.load_state_dict(torch.load(RES / "attn_best.pt", map_location="cpu"))
m.eval()
x = torch.from_numpy(images[:8].astype(np.float32))
with torch.no_grad():
    for _ in range(3):
        m(x[:1])
    t0 = time.time()
    for i in range(8):
        m(x[i:i + 1])
    fwd_ms = (time.time() - t0) / 8 * 1000
enable_mc_dropout(m)
with torch.no_grad():
    t0 = time.time()
    for _ in range(30):
        m(x[:1])
    mc_s = (time.time() - t0) / 1
json.dump({"fwd_ms": fwd_ms, "mc_s": mc_s},
          open(RES / "timing.json", "w"), indent=2)
print(f"fwd {fwd_ms:.1f} ms/slice, MC(30) {mc_s:.2f} s/slice")
