import numpy as np


def symmetric_matrix_power(matrix, power):
    """Raise a positive-definite symmetric matrix to a power."""
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    if np.any(eigenvalues <= 0):
        raise ValueError("Expected a positive-definite matrix.")

    return (
        eigenvectors
        @ np.diag(eigenvalues ** power)
        @ eigenvectors.T
    )


def coral_align(source, target, ridge=1.0):
    """
    Transform source features using regularized CORAL
    with mean alignment.

    Inputs contain features only, never defect labels.
    Target features stay in their existing coordinate system.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)

    if source.ndim != 2 or target.ndim != 2:
        raise ValueError("Source and target must be 2D tables.")

    if source.shape[1] != target.shape[1]:
        raise ValueError("Source and target need the same features.")

    if len(source) < 2 or len(target) < 2:
        raise ValueError("Each dataset needs at least two rows.")

    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Features must contain only finite numbers.")

    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive.")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)

    source_centered = source - source_mean
    target_centered = target - target_mean

    identity = np.eye(source.shape[1])

    source_cov = (
        source_centered.T @ source_centered
        / (len(source) - 1)
        + ridge * identity
    )
    target_cov = (
        target_centered.T @ target_centered
        / (len(target) - 1)
        + ridge * identity
    )

    transform = (
        symmetric_matrix_power(source_cov, -0.5)
        @ symmetric_matrix_power(target_cov, 0.5)
    )

    aligned_source = source_centered @ transform + target_mean

    if not np.isfinite(aligned_source).all():
        raise ValueError("Alignment produced invalid numbers.")

    return aligned_source
