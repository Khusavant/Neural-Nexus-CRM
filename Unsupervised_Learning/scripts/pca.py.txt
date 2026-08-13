from sklearn.decomposition import PCA


def apply_pca(X, n_components=2):
    """
    Reduce the feature space using PCA.
    """

    pca = PCA(n_components=n_components)

    X_pca = pca.fit_transform(X)

    return pca, X_pca