import numpy as np
from scipy.linalg import eigh


class LinearTCA:
    """
    Regularized primal linear TCA.

    Minimize projected squared domain-mean difference
    plus an L2 penalty, subject to a regularized
    pooled-covariance constraint.

    Source and target inputs must contain features only.
    """

    def __init__(self, n_components=10, regularization=1.0, jitter=1e-8):
        self.n_components = n_components
        self.regularization = regularization
        self.jitter = jitter

    def fit(self, source, target):
        source = np.asarray(source, dtype=float)
        target = np.asarray(target, dtype=float)

        if source.ndim != 2 or target.ndim != 2:
            raise ValueError("Source and target must be 2D.")

        if source.shape[1] != target.shape[1]:
            raise ValueError("Source and target need matching features.")

        if len(source) < 2 or len(target) < 2:
            raise ValueError("Each domain needs at least two rows.")

        if not np.isfinite(source).all() or not np.isfinite(target).all():
            raise ValueError("Inputs must contain only finite values.")

        feature_count = source.shape[1]

        if not isinstance(self.n_components, int):
            raise ValueError("n_components must be an integer.")

        if not 1 <= self.n_components <= feature_count:
            raise ValueError("Invalid number of components.")

        if (
            not np.isfinite(self.regularization)
            or not np.isfinite(self.jitter)
            or self.regularization <= 0
            or self.jitter <= 0
        ):
            raise ValueError("Regularization and jitter must be positive.")

        pooled = np.vstack([source, target])
        self.mean_ = pooled.mean(axis=0)
        centered = pooled - self.mean_

        # Linear-kernel MMD: squared difference between domain means.
        mean_difference = source.mean(axis=0) - target.mean(axis=0)
        discrepancy = np.outer(mean_difference, mean_difference)

        identity = np.eye(feature_count)

        objective = discrepancy + self.regularization * identity
        covariance = centered.T @ centered / (len(pooled) - 1)
        constraint = covariance + self.jitter * identity

        # Solve A w = eigenvalue * B w.
        # Smallest eigenvalues give the lowest objective directions.
        eigenvalues, eigenvectors = eigh(objective, constraint)

        self.components_ = eigenvectors[:, :self.n_components]
        self.eigenvalues_ = eigenvalues[:self.n_components]
        self.n_features_in_ = feature_count

        # Numerical check: the selected directions satisfy the constraint.
        gram = self.components_.T @ constraint @ self.components_
        if not np.allclose(
            gram, np.eye(self.n_components), rtol=1e-5, atol=1e-6
        ):
            raise ValueError("TCA covariance-constraint check failed.")

        return self

    def transform(self, data):
        if not hasattr(self, "components_"):
            raise ValueError("Call fit before transform.")

        data = np.asarray(data, dtype=float)

        if data.ndim != 2 or data.shape[1] != self.n_features_in_:
            raise ValueError("Input feature dimensions do not match.")

        if not np.isfinite(data).all():
            raise ValueError("Input contains invalid values.")

        transformed = (data - self.mean_) @ self.components_

        if not np.isfinite(transformed).all():
            raise ValueError("Transformation produced invalid values.")

        return transformed
