"""K-Means fitting and silhouette-based cluster selection."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from .data import FEATURE_COLUMNS, validate_data


def fit_best_model(frame, max_clusters=8, random_state=42):
    validate_data(frame)
    n = len(frame)
    if not isinstance(max_clusters, int) or max_clusters < 2:
        raise ValueError("max_clusters must be an integer of at least 2.")
    upper = min(max_clusters, n - 1)
    scaler = StandardScaler()
    values = scaler.fit_transform(frame[FEATURE_COLUMNS])
    if len(set(map(tuple, values))) < 2:
        raise ValueError("Clustering requires at least two distinct feature rows.")
    scores = {}
    models = {}
    for k in range(2, upper + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(values)
        if len(set(labels)) < 2 or len(set(labels)) >= n:
            continue
        scores[k] = float(silhouette_score(values, labels))
        models[k] = (model, labels)
    if not scores:
        raise ValueError("Unable to calculate a valid silhouette score.")
    best_k = max(scores, key=scores.get)
    model, labels = models[best_k]
    result = frame.copy()
    result["cluster"] = labels.astype(int)
    return result, scores, best_k, scaler, model


def save_silhouette_plot(scores, path):
    if not scores:
        raise ValueError("At least one silhouette score is required.")
    path = str(path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(scores), list(scores.values()), marker="o")
    ax.set(title="K-Means cluster selection", xlabel="Number of clusters (k)",
           ylabel="Silhouette score")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
