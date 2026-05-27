#!/usr/bin/env python3
"""
train_surrogate.py
------------------
Train a fast surrogate model on the OpenMC pin-cell dataset.

GOAL
----
Learn the map:  6 design parameters  ->  k_eff  (and optionally mean_flux)
so you get OpenMC-like answers in microseconds instead of seconds-per-run.

The trained model IS the "compression": a ~100 KB artifact that replaces
the dataset + OpenMC + 3 GB of nuclear data for this one narrow task.

WHAT IT DOES
------------
1. Loads the CSV produced by generate_openmc_dataset.py
2. Splits into train/test (held-out test set = honest error estimate)
3. Trains a RandomForest baseline (always available via scikit-learn)
4. If xgboost is installed, also trains XGBoost (usually the best here)
5. Reports test-set error in physically meaningful units (k_eff)
6. Prints feature importances  -> a physics sanity check
7. Saves the best model to disk (joblib) for deployment

USAGE
-----
    python train_surrogate.py --csv openmc_dataset.csv --target k_eff

Predicting k_eff is the headline use. You can also --target mean_flux.
"""

import argparse
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

FEATURES = [
    "fuel_radius_cm", "clad_thickness_cm", "pitch_cm",
    "enrichment_wt_pct", "fuel_temp_K", "water_density_gcc",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="openmc_dataset.csv")
    ap.add_argument("--target", default="k_eff", choices=["k_eff", "mean_flux"])
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output model path (.joblib)")
    args = ap.parse_args()

    # --- Load & validate ---
    try:
        df = pd.read_csv(args.csv)
    except FileNotFoundError:
        sys.exit(f"ERROR: {args.csv} not found. Run the generator first.")

    missing = [c for c in FEATURES + [args.target] if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: CSV missing columns: {missing}")

    n = len(df)
    if n < 50:
        print(f"[warn] only {n} rows — results will be noisy. "
              f"Aim for 500+ for a meaningful surrogate.")

    X = df[FEATURES].values
    y = df[args.target].values
    print(f"[info] {n} samples | target = {args.target}")
    print(f"[info] target range: {y.min():.4f} .. {y.max():.4f}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_frac, random_state=args.seed
    )

    results = {}  # name -> (model, mae, r2)

    # --- Baseline: RandomForest (always available) ---
    rf = RandomForestRegressor(
        n_estimators=400, max_depth=None, n_jobs=-1, random_state=args.seed
    )
    rf.fit(X_tr, y_tr)
    pred = rf.predict(X_te)
    results["RandomForest"] = (rf, mean_absolute_error(y_te, pred), r2_score(y_te, pred))

    # --- XGBoost if available (usually the winner) ---
    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(
            n_estimators=600, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1,
            random_state=args.seed,
        )
        xgb.fit(X_tr, y_tr)
        pred = xgb.predict(X_te)
        results["XGBoost"] = (xgb, mean_absolute_error(y_te, pred), r2_score(y_te, pred))
    except ImportError:
        print("[info] xgboost not installed — skipping (pip install xgboost to add it)")

    # --- Report ---
    print("\n=== Test-set performance (held-out data) ===")
    print(f"{'model':<16}{'MAE':>12}{'R^2':>10}")
    for name, (_, mae, r2) in results.items():
        print(f"{name:<16}{mae:>12.5f}{r2:>10.4f}")

    best_name = min(results, key=lambda k: results[k][1])
    best_model, best_mae, best_r2 = results[best_name]
    print(f"\n[best] {best_name}: MAE = {best_mae:.5f}, R^2 = {best_r2:.4f}")

    if args.target == "k_eff":
        print(f"       (i.e. typical error of ~{best_mae:.4f} in k-eff. For context, "
              f"OpenMC's own statistical std on each run was ~0.003-0.005,\n"
              f"        so you cannot meaningfully beat ~that floor — the data itself is noisy.)")

    # --- Feature importances: physics sanity check ---
    if hasattr(best_model, "feature_importances_"):
        imp = sorted(zip(FEATURES, best_model.feature_importances_),
                     key=lambda x: -x[1])
        print("\n=== Feature importance (what drives the target) ===")
        for feat, val in imp:
            bar = "#" * int(val * 50)
            print(f"  {feat:<22}{val:6.3f}  {bar}")
        print("  (sanity check: for k_eff, enrichment & pitch should dominate)")

    # --- Save ---
    out = args.out or f"surrogate_{args.target}_{best_name}.joblib"
    joblib.dump({"model": best_model, "features": FEATURES, "target": args.target}, out)
    import os
    size_kb = os.path.getsize(out) / 1024
    print(f"\n[saved] {out} ({size_kb:.0f} KB)")
    print("[usage] load with:")
    print("    import joblib, numpy as np")
    print(f"    d = joblib.load('{out}')")
    print("    x = np.array([[0.45, 0.07, 1.4, 3.5, 900, 0.85]])  # one design")
    print("    print(d['model'].predict(x))")


if __name__ == "__main__":
    main()