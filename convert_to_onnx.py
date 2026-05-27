#!/usr/bin/env python3
"""
convert_to_onnx.py
------------------
Convert the trained XGBoost surrogate (.joblib) into ONNX format.

WHY ONNX?
  - Runs in browsers via onnxruntime-web (pure JS, no backend)
  - Runs on iOS / Android / .NET / C++ / Rust
  - No Python required at inference time
  - One file, portable everywhere

USAGE
  python convert_to_onnx.py
"""
import joblib
import numpy as np
from onnxmltools.convert import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
import onnxruntime as ort

IN_PATH = "surrogate_k_eff_XGBoost.joblib"
OUT_PATH = "surrogate_k_eff.onnx"
N_FEATURES = 6

print(f"[load] {IN_PATH}")
bundle = joblib.load(IN_PATH)
model = bundle["model"]
features = bundle["features"]
print(f"[info] features: {features}")

# Define the input shape: variable batch size, 6 features, float32
initial_type = [("input", FloatTensorType([None, N_FEATURES]))]

print("[convert] XGBoost -> ONNX")
onnx_model = convert_xgboost(model, initial_types=initial_type, target_opset=12)

with open(OUT_PATH, "wb") as f:
    f.write(onnx_model.SerializeToString())

import os
size_kb = os.path.getsize(OUT_PATH) / 1024
print(f"[saved] {OUT_PATH} ({size_kb:.1f} KB)")

# --- Verify: prediction must match the original model ---
print("\n[verify] running both models on the same input...")
test_x = np.array([[0.45, 0.07, 1.4, 3.5, 900, 0.85]], dtype=np.float32)

xgb_pred = model.predict(test_x)[0]

sess = ort.InferenceSession(OUT_PATH)
onnx_pred = sess.run(None, {"input": test_x})[0].ravel()[0]

print(f"  XGBoost says: k_eff = {xgb_pred:.6f}")
print(f"  ONNX says:    k_eff = {onnx_pred:.6f}")
print(f"  difference:   {abs(xgb_pred - onnx_pred):.2e}")
if abs(xgb_pred - onnx_pred) < 1e-4:
    print("[ok] ONNX model matches XGBoost — safe to deploy")
else:
    print("[warn] mismatch — check conversion settings")
