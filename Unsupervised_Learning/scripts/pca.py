"""
pca.py

Reusable PCA functionality for dimensionality reduction
and visualization of customer clustering results.
"""

from sklearn.decomposition import PCA


def apply_pca(X_scaled, n_components=2):
    """
    Apply Principal Component Analysis.

    Parameters
    ----------
    X_scaled : numpy.ndarray
        Scaled feature matrix.

    n_components : int
        Number of principal components.

    Returns
    -------
    X_pca : numpy.ndarray
        PCA-transformed data.

    pca : PCA
        Fitted PCA model.
    """

    pca = PCA(
        n_components=n_components,
        random_state=None
    )

    X_pca = pca.fit_transform(X_scaled)

    return X_pca, pca


def explained_variance(pca):
    """
    Return explained variance information.

    Parameters
    ----------
    pca : PCA
        Fitted PCA model.

    Returns
    -------
    variance_ratio : numpy.ndarray
        Explained variance ratio for each component.

    total_variance : float
        Total explained variance.
    """

    variance_ratio = pca.explained_variance_ratio_
    total_variance = variance_ratio.sum()

    return variance_ratio, total_variance