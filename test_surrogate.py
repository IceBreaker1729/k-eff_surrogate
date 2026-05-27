import joblib, numpy as np
d = joblib.load("surrogate_k_eff_XGBoost.joblib")   # use whatever name ls showed
x = np.array([[0.45, 0.07, 1.4, 3.5, 900, 0.85]])    # one design: the 6 inputs
print(d["model"].predict(x))                          # predicted k_eff, instantly