"""Synthetic data generation and input validation."""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "patient_id", "appointments", "avg_lead_days",
    "cancellation_rate", "no_show_rate", "avg_wait_minutes"
]
FEATURE_COLUMNS = REQUIRED_COLUMNS[1:]


def generate_sample_data(n_samples=600, random_state=42):
    if not isinstance(n_samples, int) or n_samples < 3:
        raise ValueError("n_samples must be an integer of at least 3.")
    rng = np.random.default_rng(random_state)
    segments = rng.choice(3, size=n_samples, p=[0.40, 0.35, 0.25])
    rows = []
    profiles = [
        ((2, 2), (4, 5), (0.08, 0.10), (0.03, 0.05), (15, 8)),
        ((7, 3), (12, 7), (0.18, 0.12), (0.10, 0.08), (28, 12)),
        ((4, 2), (25, 12), (0.38, 0.18), (0.25, 0.15), (42, 15)),
    ]
    for i, segment in enumerate(segments):
        appt_mu, appt_sd = profiles[segment][0]
        lead_mu, lead_sd = profiles[segment][1]
        cancel_mu, cancel_sd = profiles[segment][2]
        noshow_mu, noshow_sd = profiles[segment][3]
        wait_mu, wait_sd = profiles[segment][4]
        rows.append({
            "patient_id": f"P{i+1:05d}",
            "appointments": max(1, int(rng.normal(appt_mu, appt_sd))),
            "avg_lead_days": max(0.0, rng.normal(lead_mu, lead_sd)),
            "cancellation_rate": float(np.clip(rng.normal(cancel_mu, cancel_sd), 0, 1)),
            "no_show_rate": float(np.clip(rng.normal(noshow_mu, noshow_sd), 0, 1)),
            "avg_wait_minutes": max(0.0, rng.normal(wait_mu, wait_sd))
        })
    return pd.DataFrame(rows)


def validate_data(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Input data must be a non-empty pandas DataFrame.")
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValueError("patient_id values must be present and unique.")
    numeric = frame[FEATURE_COLUMNS]
    if numeric.isna().any().any():
        raise ValueError("Feature columns cannot contain missing values.")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Feature values must be finite numbers.")
    if (numeric < 0).any().any():
        raise ValueError("Feature values cannot be negative.")
    for col in ("cancellation_rate", "no_show_rate"):
        if (frame[col] > 1).any():
            raise ValueError(f"{col} must be between 0 and 1.")
    if (frame["appointments"] < 1).any():
        raise ValueError("appointments must be at least 1.")
    return frame
