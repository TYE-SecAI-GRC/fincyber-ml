"""Generate small synthetic files with the same schema as LycoS18 and BAF, ONLY to check that
the pipeline runs end to end. Numbers produced from these files are meaningless; never report them."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")
(out / "baf").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# ---- LycoS18-like flows
classes = {"Benign": 60000, "DoS Hulk": 3000, "DDoS HOIC": 2500, "DDoS LOIC-HTTP": 800, "FTP-Patator": 900,
           "SSH-Patator": 700, "Bot": 900, "DoS GoldenEye": 400, "DoS Slowloris": 200, "DoS Slowhttptest": 300,
           "DDoS LOIC-UDP": 100, "Web Attack - Brute Force": 60, "Web Attack - XSS": 40, "Web Attack - Sql Injection": 20}
rows = []
for i, (c, n) in enumerate(classes.items()):
    shift = 0 if c == "Benign" else (i % 5) + 1
    X = rng.lognormal(mean=1 + 0.3 * shift, sigma=1.0, size=(n, 20))
    df = pd.DataFrame(X, columns=[f"feat_{j}" for j in range(20)])
    df["flow_id"] = rng.integers(0, 1e9, n)
    df["src_ip"] = "10.0.0.1"
    df["dst_port"] = rng.choice([80, 443, 21, 22], n)
    df["timestamp"] = "2018-02-14"
    df["label"] = c
    rows.append(df)
pd.concat(rows).sample(frac=1, random_state=0).to_csv(out / "lycos_synth.csv", index=False)

# ---- BAF-like applications (months 0-7)
def baf(n, drift):
    m = rng.integers(0, 8, n)
    p = 0.011 + (0.006 * m / 7 if drift else 0)
    y = (rng.random(n) < p).astype(int)
    d = pd.DataFrame({
        "fraud_bool": y,
        "income": rng.choice(np.round(np.arange(0.1, 1.0, 0.1), 1), n),
        "name_email_similarity": np.clip(rng.normal(0.5 - 0.25 * y, 0.25), 0, 1),
        "customer_age": rng.choice([20, 30, 40, 50, 60], n),
        "velocity_6h": rng.gamma(2, 2000, n) * (1 + 0.5 * y),
        "credit_risk_score": rng.normal(130 + 40 * y - (25 * y * m / 7 if drift else 0), 60),
        "email_is_free": rng.integers(0, 2, n),
        "phone_home_valid": rng.integers(0, 2, n),
        "phone_mobile_valid": rng.integers(0, 2, n),
        "session_length_in_minutes": rng.gamma(2, 4, n),
        "device_os": rng.choice(["windows", "linux", "macintosh", "x11", "other"], n),
        "keep_alive_session": rng.integers(0, 2, n),
        "has_other_cards": rng.integers(0, 2, n),
        "proposed_credit_limit": rng.choice([200, 500, 1000, 1500, 2000], n),
        "foreign_request": rng.integers(0, 2, n),
        "source": rng.choice(["INTERNET", "TELEAPP"], n, p=[0.99, 0.01]),
        "payment_type": rng.choice(["AA", "AB", "AC", "AD"], n),
        "month": m})
    return d

baf(60000, False).to_csv(out / "baf" / "Base.csv", index=False)
baf(60000, True).to_csv(out / "baf" / "Variant IV.csv", index=False)
print("synthetic data written to", out.resolve())
