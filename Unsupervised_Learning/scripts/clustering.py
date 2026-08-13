from sklearn.cluster import KMeans


def train_kmeans(X, n_clusters=3):
    """
    Train a K-Means clustering model.

    Parameters:
        X : scaled feature matrix
        n_clusters : number of clusters

    Returns:
        model : trained K-Means model
        labels : cluster labels for each customer
    """

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    return model, labels