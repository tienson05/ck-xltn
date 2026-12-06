"""Numerically stable diagonal-covariance Gaussian-mixture utilities."""

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans


class DiagonalGMM:
    """A diagonal Gaussian mixture with validated, normalized parameters."""

    def __init__(self, weights, means, variances, var_floor=1e-3):
        self.var_floor = float(var_floor)
        if self.var_floor <= 0:
            raise ValueError("var_floor must be positive")
        self.set_parameters(weights, means, variances)

    @classmethod
    def initialize(cls, samples, n_mixes, var_floor=1e-3, random_state=42):
        values = np.asarray(samples, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("GMM initialization requires a non-empty 2-D sample array")
        if not np.all(np.isfinite(values)):
            raise ValueError("GMM initialization samples contain NaN or Inf")
        if n_mixes < 1:
            raise ValueError("n_mixes must be positive")

        effective_mixes = min(int(n_mixes), len(values))
        if effective_mixes == 1:
            centers = np.mean(values, axis=0, keepdims=True)
        else:
            clustering = KMeans(
                n_clusters=effective_mixes,
                n_init=1,
                random_state=random_state,
            )
            clustering.fit(values)
            centers = clustering.cluster_centers_

        if effective_mixes < n_mixes:
            repetitions = np.resize(np.arange(effective_mixes), n_mixes)
            centers = centers[repetitions]
        weights = np.full(n_mixes, 1.0 / n_mixes)
        variance = np.maximum(np.var(values, axis=0), var_floor)
        variances = np.repeat(variance[None, :], n_mixes, axis=0)
        return cls(weights, centers, variances, var_floor=var_floor)

    def set_parameters(self, weights, means, variances):
        weights = np.asarray(weights, dtype=np.float64)
        means = np.asarray(means, dtype=np.float64)
        variances = np.asarray(variances, dtype=np.float64)
        if weights.ndim != 1 or means.ndim != 2 or variances.shape != means.shape:
            raise ValueError("Expected weights (M,), means (M,D), and matching variances")
        if len(weights) != len(means) or len(weights) == 0:
            raise ValueError("GMM weights and components do not match")
        if np.any(weights < 0) or not np.all(np.isfinite(weights)):
            raise ValueError("GMM weights must be finite and non-negative")
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(variances)):
            raise ValueError("GMM parameters must be finite")
        if np.any(weights.sum() <= 0):
            raise ValueError("GMM must have positive total mixture weight")
        self.weights_ = np.maximum(weights, np.finfo(np.float64).tiny)
        self.weights_ /= self.weights_.sum()
        self.means_ = means.copy()
        self.variances_ = np.maximum(variances, self.var_floor)

    def log_component_prob(self, observations):
        """Return log p(x_t, component_m) with shape (T, M)."""
        values = np.asarray(observations, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.means_.shape[1]:
            raise ValueError("Observations must have shape (frames, GMM feature dimension)")
        if not np.all(np.isfinite(values)):
            raise ValueError("Observations contain NaN or Inf")
        difference = values[:, None, :] - self.means_[None, :, :]
        log_gaussian = -0.5 * (
            values.shape[1] * np.log(2.0 * np.pi)
            + np.sum(np.log(self.variances_), axis=1)[None, :]
            + np.sum(np.square(difference) / self.variances_[None, :, :], axis=2)
        )
        return log_gaussian + np.log(self.weights_)[None, :]

    def log_prob(self, observations):
        """Return log p(x_t) for every observation frame."""
        return logsumexp(self.log_component_prob(observations), axis=1)

    def update_from_sufficient_statistics(self, counts, first_moments, second_moments):
        """Update mixture weights, means, and variances from weighted moments."""
        counts = np.asarray(counts, dtype=np.float64)
        first = np.asarray(first_moments, dtype=np.float64)
        second = np.asarray(second_moments, dtype=np.float64)
        if counts.shape != self.weights_.shape:
            raise ValueError("Mixture counts have an unexpected shape")
        if first.shape != self.means_.shape or second.shape != self.means_.shape:
            raise ValueError("GMM sufficient statistics have an unexpected shape")
        if not (
            np.all(np.isfinite(counts))
            and np.all(np.isfinite(first))
            and np.all(np.isfinite(second))
        ):
            raise ValueError("GMM sufficient statistics must be finite")
        if np.any(counts < 0):
            raise ValueError("GMM mixture counts cannot be negative")

        active = counts > np.finfo(np.float64).tiny
        if not np.any(active):
            return
        weights = np.maximum(counts, np.finfo(np.float64).tiny)
        weights /= weights.sum()
        means = self.means_.copy()
        variances = self.variances_.copy()
        means[active] = first[active] / counts[active, None]
        variances[active] = np.maximum(
            second[active] / counts[active, None] - np.square(means[active]),
            self.var_floor,
        )
        self.set_parameters(weights, means, variances)
