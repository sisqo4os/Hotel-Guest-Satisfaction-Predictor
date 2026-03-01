#!/usr/bin/env python3
"""
=============================================================
 Model : Hotel Guest Satisfaction Predictor
 File  : hotel_satisfaction.onnx
 Input : features  shape [1, 5]  float32
 Output: satisfaction_score  shape [1, 1]         float32
 Score < 0.5  → LIKELY DISSATISFIED ⚠️
 Score ≥ 0.5  → LIKELY SATISFIED ✅

 Run   : python run_hotel_satisfaction.py
 Needs : pip install onnxruntime numpy
=============================================================
"""

import numpy as np
import onnxruntime as rt
import os, sys

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hotel_satisfaction.onnx")

FEATURES = [
    ('room_cleanliness', 'Cleanliness rating 0–1', '0.0–1.0'),
    ('staff_friendliness', 'Staff quality 0–1', '0.0–1.0'),
    ('amenity_quality', 'Amenity condition 0–1', '0.0–1.0'),
    ('checkin_speed', 'Check-in speed 0–1', '0.0–1.0'),
    ('value_perception', 'Value for money 0–1', '0.0–1.0'),
]

LABEL_LOW  = "LIKELY DISSATISFIED ⚠️"
LABEL_HIGH = "LIKELY SATISFIED ✅"

# ── load model ──────────────────────────────────────────────────────────────
print(f"\nLoading {MODEL_FILE} ...")
try:
    session = rt.InferenceSession(MODEL_FILE)
except Exception as e:
    print(f"  ERROR: {e}")
    sys.exit(1)
print("  Model loaded OK\n")

def predict(values: list) -> dict:
    """
    Run inference.
    Args:
        values: list of 5 floats (in order of FEATURES above)
    Returns:
        dict with keys: score, label, confidence, bar
    """
    x      = np.array([values], dtype=np.float32)
    raw    = float(session.run(None, {"features": x})[0][0][0])
    label  = LABEL_HIGH if raw >= 0.5 else LABEL_LOW
    conf   = raw if raw >= 0.5 else 1.0 - raw
    filled = int(conf * 20)
    bar    = "█" * filled + "░" * (20 - filled)
    return {"score": raw, "label": label, "confidence": conf, "bar": bar}

def show(result: dict, values: list, scenario: str = ""):
    if scenario:
        print(f"  Scenario   : {scenario}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.6f}")
    print()

# ── built-in demo ────────────────────────────────────────────────────────────
SAMPLES = [
    {"label": "Poor experience", "values": [0.3, 0.2, 0.2, 0.2, 0.2], "expected": "LIKELY DISSATISFIED"},
    {"label": "Excellent stay", "values": [0.95, 0.95, 0.9, 0.9, 0.9], "expected": "LIKELY SATISFIED"},
    {"label": "Average hotel", "values": [0.7, 0.7, 0.6, 0.6, 0.6], "expected": "LIKELY SATISFIED"},
]

print("=" * 60)
print(f"  Hotel Guest Satisfaction Predictor — Demo")
print("=" * 60 + "\n")
for s in SAMPLES:
    show(predict(s["values"]), s["values"], s["label"])

# ── interactive prompt ───────────────────────────────────────────────────────
feature_names = [f[0] for f in FEATURES]
print("✏️  Enter {} comma-separated values (or \'quit\'): ".format(5))
print("   Features: " + ", ".join(feature_names) + "\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break
    if not raw:
        continue
    try:
        vals = [float(x.strip()) for x in raw.split(",")]
        if len(vals) != 5:
            print(f"   ⚠  Need exactly 5 values.  Got {len(vals)}.\n")
            continue
        show(predict(vals), vals)
    except ValueError:
        print("   ⚠  Numbers only, please.\n")
