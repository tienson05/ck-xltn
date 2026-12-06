"""Left-to-right GMM-HMM algorithms and Baum-Welch training."""

from src.gmm_hmm import GaussianMixtureHMM, TrainingMonitor


class HiddenMarkovModel(GaussianMixtureHMM):
    """Public HMM class backed by diagonal GMM emissions."""


def forward_algorithm(model, observations):
    """Run the forward recursion; return log likelihood and log-alpha table."""
    return model.forward(observations)


def viterbi_algorithm(model, observations):
    """Run Viterbi decoding; return the state sequence and path log probability."""
    return model.decode(observations)


def baum_welch_algorithm(model, observation_sequences):
    """Fit the supplied HMM in place using Baum-Welch and return it."""
    return model.fit(observation_sequences)


__all__ = [
    "HiddenMarkovModel",
    "GaussianMixtureHMM",
    "TrainingMonitor",
    "forward_algorithm",
    "viterbi_algorithm",
    "baum_welch_algorithm",
]
