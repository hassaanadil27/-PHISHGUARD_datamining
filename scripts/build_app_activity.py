"""Build the real held-out activity sample used by the PhishGuard dashboard.

This does not train or tune anything. It takes a deterministic stratified
sample of the untouched test partition, scores it with the deployed bundle, and
writes an audit-friendly CSV. The app labels these rows as benchmark activity,
never as user scans.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.predictor import domain_report, load_predictor  # noqa: E402
from app.url_features import url_features  # noqa: E402

TEST_URLS = ROOT / "data" / "splits" / "test_urls.csv"
OUT_DIR = ROOT / "results" / "app"
OUT_CSV = OUT_DIR / "benchmark_activity.csv"
OUT_SUMMARY = OUT_DIR / "benchmark_activity_summary.json"
SEED = 42
PER_CLASS = 120


def main() -> None:
    frame = pd.read_csv(TEST_URLS)
    frame["is_phishing"] = frame["is_phishing"].astype(int)

    parts = []
    for label, group in frame.groupby("is_phishing"):
        parts.append(group.sample(n=min(PER_CLASS, len(group)), random_state=SEED))
    sample = pd.concat(parts).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    predictor = load_predictor()
    scores = predictor.predict_scores(sample["URL"].astype(str).tolist())
    threshold = float(predictor.threshold)
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    rows = []
    for i, (_, row) in enumerate(sample.iterrows()):
        url = str(row["URL"])
        probability = float(scores[i])
        predicted = "Phishing" if probability >= threshold else "Legitimate"
        risk = "High" if probability >= threshold else ("Medium" if probability >= threshold * 0.5 else "Low")
        feats = url_features(url)
        report = domain_report(url)
        rows.append(
            {
                "record_id": f"BENCH-{i + 1:04d}",
                "batch": (i // 12) + 1,
                "evaluated_at": now,
                "url": url,
                "host": report["host"],
                "actual_label": "Phishing" if int(row["is_phishing"]) == 1 else "Legitimate",
                "predicted_label": predicted,
                "phishing_probability": round(probability, 6),
                "threshold": round(threshold, 4),
                "risk_level": risk,
                "confidence": round(probability if predicted == "Phishing" else 1.0 - probability, 6),
                "threat_type": "Credential phishing" if predicted == "Phishing" else "No phishing signal",
                "detection_source": "Held-out test sample",
                "correct": bool((predicted == "Phishing") == (int(row["is_phishing"]) == 1)),
                "url_length": int(feats["url_length"]),
                "is_https": int(feats["is_https"]),
                "num_suspicious_words": int(feats["num_suspicious_words"]),
                "entropy": round(float(feats["entropy"]), 4),
                "has_path": int(feats["has_path"]),
                "brand_in_subdomain_or_path": int(feats["brand_in_subdomain_or_path"]),
            }
        )

    out = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    summary = {
        "generated_at": now,
        "source": "data/splits/test_urls.csv (untouched held-out test partition)",
        "model": "models/phishguard_bundle.joblib",
        "threshold": threshold,
        "n": int(len(out)),
        "actual_phishing": int((out["actual_label"] == "Phishing").sum()),
        "actual_legitimate": int((out["actual_label"] == "Legitimate").sum()),
        "predicted_phishing": int((out["predicted_label"] == "Phishing").sum()),
        "predicted_legitimate": int((out["predicted_label"] == "Legitimate").sum()),
        "risk_counts": {k: int(v) for k, v in out["risk_level"].value_counts().items()},
        "correct": int(out["correct"].sum()),
        "note": "Benchmark activity only. These are not user scans and are never used for training.",
    }
    import json

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_CSV} ({len(out)} rows)")
    print(f"Wrote {OUT_SUMMARY}")
    print(summary)


if __name__ == "__main__":
    main()
