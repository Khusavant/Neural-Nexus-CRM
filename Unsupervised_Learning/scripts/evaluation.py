"""
evaluation.py

Evaluation utilities for clustering models.
"""

import numpy as np

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)


def calculate_silhouette(X, labels):
    """
    Calculate the Silhouette Score.

    Noise points labeled -1 are excluded when present.

    Parameters
    ----------
    X : numpy.ndarray
        Feature matrix.

    labels : numpy.ndarray
        Cluster labels.

    Returns
    -------
    score : float
        Silhouette Score.
    """

    labels = np.asarray(labels)

    # Remove DBSCAN noise points
    mask = labels != -1

    X_valid = X[mask]
    labels_valid = labels[mask]

    # Silhouette requires at least two clusters
    if len(np.unique(labels_valid)) < 2:
        return np.nan

    return silhouette_score(
        X_valid,
        labels_valid
    )


def calculate_davies_bouldin(X, labels):
    """
    Calculate the Davies-Bouldin Index.

    Noise points labeled -1 are excluded.

    Parameters
    ----------
    X : numpy.ndarray
        Feature matrix.

    labels : numpy.ndarray
        Cluster labels.

    Returns
    -------
    score : float
        Davies-Bouldin Index.
    """

    labels = np.asarray(labels)

    # Remove DBSCAN noise points
    mask = labels != -1

    X_valid = X[mask]
    labels_valid = labels[mask]

    # Davies-Bouldin requires at least two clusters
    if len(np.unique(labels_valid)) < 2:
        return np.nan

    return davies_bouldin_score(
        X_valid,
        labels_valid
    )


def cluster_distribution(labels):
    """
    Calculate cluster counts and percentages.

    Parameters
    ----------
    labels : numpy.ndarray
        Cluster labels.

    Returns
    -------
    distribution : pandas.DataFrame
        Cluster counts and percentages.
    """

    import pandas as pd

    labels = pd.Series(labels, name="Cluster")

    counts = labels.value_counts().sort_index()

    percentages = (
        counts / len(labels) * 100
    ).round(2)

    distribution = pd.DataFrame({
        "Customer Count": counts,
        "Percentage": percentages
    })

    return distribution