import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering


def scale_features(X):
    """
    Standardize input features using StandardScaler.

    Parameters
    ----------
    X : pandas.DataFrame or numpy.ndarray
        Input feature matrix.

    Returns
    -------
    X_scaled : numpy.ndarray
        Scaled feature matrix.

    scaler : StandardScaler
        Fitted scaler.
    """

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler


def train_kmeans(X_scaled, n_clusters=3):
    """
    Train the final K-Means clustering model.

    Parameters
    ----------
    X_scaled : numpy.ndarray
        Scaled feature matrix.

    n_clusters : int
        Number of clusters.

    Returns
    -------
    model : KMeans
        Trained K-Means model.

    labels : numpy.ndarray
        Cluster labels.
    """

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    return model, labels


def train_dbscan(X_scaled, eps=0.5, min_samples=5):
    """
    Train a DBSCAN clustering model.

    Parameters
    ----------
    X_scaled : numpy.ndarray
        Scaled feature matrix.

    eps : float
        Maximum distance between two samples for them
        to be considered neighbors.

    min_samples : int
        Minimum number of samples required to form a dense region.

    Returns
    -------
    model : DBSCAN
        Trained DBSCAN model.

    labels : numpy.ndarray
        Cluster labels.
    """

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    labels = model.fit_predict(X_scaled)

    return model, labels


def train_hierarchical(X_scaled, n_clusters=2):
    """
    Train an Agglomerative (Hierarchical) Clustering model.

    Parameters
    ----------
    X_scaled : numpy.ndarray
        Scaled feature matrix.

    n_clusters : int
        Number of clusters.

    Returns
    -------
    model : AgglomerativeClustering
        Trained hierarchical clustering model.

    labels : numpy.ndarray
        Cluster labels.
    """

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    labels = model.fit_predict(X_scaled)

    return model, labels