"""Log-domain forward, Viterbi, and Baum-Welch for left-to-right GMM-HMMs."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logsumexp

from src.gmm import DiagonalGMM


@njit(cache=True)
def _forward_recursion(log_emissions, log_transitions, log_start):
    frame_count, state_count = log_emissions.shape
    alpha = np.full((frame_count, state_count), -np.inf)
    alpha[0] = log_start + log_emissions[0]
    for frame in range(1, frame_count):
        for state in range(state_count):
            incoming = alpha[frame - 1, state] + log_transitions[state, state]
            if state > 0:
                incoming = np.logaddexp(
                    incoming,
                    alpha[frame - 1, state - 1]
                    + log_transitions[state - 1, state],
                )
            alpha[frame, state] = log_emissions[frame, state] + incoming
    return alpha


@njit(cache=True)
def _backward_recursion(log_emissions, log_transitions):
    frame_count, state_count = log_emissions.shape
    beta = np.full((frame_count, state_count), -np.inf)
    beta[-1] = 0.0
    for frame in range(frame_count - 2, -1, -1):
        for state in range(state_count):
            outgoing = (
                log_transitions[state, state]
                + log_emissions[frame + 1, state]
                + beta[frame + 1, state]
            )
            if state + 1 < state_count:
                outgoing = np.logaddexp(
                    outgoing,
                    log_transitions[state, state + 1]
                    + log_emissions[frame + 1, state + 1]
                    + beta[frame + 1, state + 1],
                )
            beta[frame, state] = outgoing
    return beta


@njit(cache=True)
def _viterbi_recursion(log_emissions, log_transitions, log_start):
    frame_count, state_count = log_emissions.shape
    delta = np.full((frame_count, state_count), -np.inf)
    backpointers = np.zeros((frame_count, state_count), dtype=np.int64)
    delta[0] = log_start + log_emissions[0]
    for frame in range(1, frame_count):
        for state in range(state_count):
            best_score = (
                delta[frame - 1, state] + log_transitions[state, state]
            )
            best_state = state
            if state > 0:
                previous_score = (
                    delta[frame - 1, state - 1]
                    + log_transitions[state - 1, state]
                )
                if previous_score > best_score:
                    best_score = previous_score
                    best_state = state - 1
            delta[frame, state] = best_score + log_emissions[frame, state]
            backpointers[frame, state] = best_state
    return delta, backpointers


@dataclass
class TrainingMonitor:
    history: list


class GaussianMixtureHMM:
    """Diagonal-covariance GMM-HMM with self/next-state transitions."""

    def __setstate__(self, state):
        """Load older pickles using the historical any-state termination rule."""
        self.__dict__.update(state)
        if "terminal_state_only" not in state:
            self.terminal_state_only = False

    def __init__(
        self,
        n_states,
        n_mixes,
        n_features=39,
        max_iter=100,
        tol=1e-3,
        var_floor=1e-3,
        random_state=42,
        transition_prior=1e-3,
        terminal_state_only=False,
    ):
        if n_states < 1 or n_mixes < 1 or n_features < 1:
            raise ValueError("n_states, n_mixes, and n_features must be positive")
        if max_iter < 1 or tol < 0 or var_floor <= 0 or transition_prior < 0:
            raise ValueError("Invalid Baum-Welch convergence or variance settings")
        self.n_components = int(n_states)
        self.n_states = int(n_states)
        self.n_mixes = int(n_mixes)
        self.n_features = int(n_features)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.var_floor = float(var_floor)
        self.transition_prior = float(transition_prior)
        self.terminal_state_only = bool(terminal_state_only)
        self.random_state = random_state
        self.startprob_ = np.zeros(self.n_states, dtype=np.float64)
        self.startprob_[0] = 1.0
        self.transmat_ = self._initial_transition_matrix()
        self.weights_ = np.full(
            (self.n_states, self.n_mixes), 1.0 / self.n_mixes, dtype=np.float64
        )
        self.means_ = np.zeros(
            (self.n_states, self.n_mixes, self.n_features), dtype=np.float64
        )
        self.covars_ = np.ones_like(self.means_)
        self.monitor_ = TrainingMonitor([])
        self.is_fitted_ = False

    def _initial_transition_matrix(self):
        transitions = np.zeros((self.n_states, self.n_states), dtype=np.float64)
        for state in range(self.n_states - 1):
            transitions[state, state] = 0.5
            transitions[state, state + 1] = 0.5
        transitions[-1, -1] = 1.0
        return transitions

    def _validate_sequence(self, observations):
        sequence = np.asarray(observations, dtype=np.float64)
        if sequence.ndim != 2 or sequence.shape[0] == 0:
            raise ValueError("Observations must be a non-empty (frames, features) array")
        if sequence.shape[1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} observation features, got {sequence.shape[1]}"
            )
        if not np.all(np.isfinite(sequence)):
            raise ValueError("Observations contain NaN or Inf")
        return sequence

    def _validate_sequences(self, sequences):
        if isinstance(sequences, np.ndarray) and sequences.ndim == 2:
            sequences = [sequences]
        result = [self._validate_sequence(sequence) for sequence in sequences]
        if not result:
            raise ValueError("At least one observation sequence is required")
        return result

    def _initialize_emissions(self, sequences):
        rng = np.random.default_rng(self.random_state)
        state_frames = [[] for _ in range(self.n_states)]
        all_frames = np.concatenate(sequences, axis=0)
        for sequence in sequences:
            boundaries = np.linspace(0, len(sequence), self.n_states + 1, dtype=int)
            for state in range(self.n_states):
                start, end = boundaries[state], boundaries[state + 1]
                if start < end:
                    state_frames[state].append(sequence[start:end])

        for state, chunks in enumerate(state_frames):
            if not chunks:
                position = round((state + 0.5) * (len(all_frames) - 1) / self.n_states)
                samples = all_frames[position:position + 1]
            else:
                samples = np.concatenate(chunks, axis=0)
            mixture = DiagonalGMM.initialize(
                samples,
                self.n_mixes,
                var_floor=self.var_floor,
                random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
            )
            self.weights_[state] = mixture.weights_
            self.means_[state] = mixture.means_
            self.covars_[state] = mixture.variances_

    def _log_emission_components(self, sequence):
        component_logs = [
            DiagonalGMM(
                self.weights_[state],
                self.means_[state],
                self.covars_[state],
                var_floor=self.var_floor,
            ).log_component_prob(sequence)
            for state in range(self.n_states)
        ]
        return np.stack(component_logs, axis=1)

    def _log_emissions(self, sequence):
        return logsumexp(self._log_emission_components(sequence), axis=2)

    def _log_transition_matrix(self):
        with np.errstate(divide="ignore"):
            return np.log(self.transmat_)

    def forward(self, observations):
        """Return log P(O|model) and the log-forward table."""
        sequence = self._validate_sequence(observations)
        log_emissions = self._log_emissions(sequence)
        log_transitions = self._log_transition_matrix()
        with np.errstate(divide="ignore"):
            log_start = np.log(self.startprob_)

        alpha = _forward_recursion(log_emissions, log_transitions, log_start)
        log_likelihood = (
            alpha[-1, -1]
            if self.terminal_state_only
            else logsumexp(alpha[-1])
        )
        return float(log_likelihood), alpha

    def score(self, observations):
        """Return log P(O|model), matching the common HMM scoring interface."""
        return self.forward(observations)[0]

    def _backward(self, log_emissions):
        beta = _backward_recursion(
            log_emissions, self._log_transition_matrix()
        )
        if self.terminal_state_only:
            beta[-1, :-1] = -np.inf
        return beta

    def predict(self, observations):
        """Return the maximum-probability state at each frame using Viterbi."""
        return self.decode(observations)[0]

    def decode(self, observations):
        """Return the Viterbi state path and its joint log-probability."""
        sequence = self._validate_sequence(observations)
        log_emissions = self._log_emissions(sequence)
        log_transitions = self._log_transition_matrix()
        with np.errstate(divide="ignore"):
            log_start = np.log(self.startprob_)

        delta, backpointers = _viterbi_recursion(
            log_emissions, log_transitions, log_start
        )

        final_state = (
            self.n_states - 1
            if self.terminal_state_only
            else int(np.argmax(delta[-1]))
        )
        best_score = float(delta[-1, final_state])
        states = np.empty(len(sequence), dtype=np.int64)
        states[-1] = final_state
        for frame in range(len(sequence) - 1, 0, -1):
            states[frame - 1] = backpointers[frame, states[frame]]
        return states, best_score

    def _expectation(self, sequence):
        log_component_emissions = self._log_emission_components(sequence)
        log_emissions = logsumexp(log_component_emissions, axis=2)
        log_transitions = self._log_transition_matrix()
        with np.errstate(divide="ignore"):
            log_start = np.log(self.startprob_)

        alpha = _forward_recursion(log_emissions, log_transitions, log_start)

        log_likelihood = float(
            alpha[-1, -1]
            if self.terminal_state_only
            else logsumexp(alpha[-1])
        )
        beta = _backward_recursion(log_emissions, log_transitions)
        if self.terminal_state_only:
            beta[-1, :-1] = -np.inf
        log_gamma = alpha + beta - log_likelihood
        gamma = np.exp(log_gamma)
        gamma = np.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0)

        if len(sequence) > 1:
            log_xi = (
                alpha[:-1, :, None]
                + log_transitions[None, :, :]
                + log_emissions[1:, None, :]
                + beta[1:, None, :]
                - log_likelihood
            )
            xi = np.exp(log_xi)
            xi = np.nan_to_num(xi, nan=0.0, posinf=0.0, neginf=0.0)
            transition_counts = np.sum(xi, axis=0)
        else:
            transition_counts = np.zeros_like(self.transmat_)

        log_component_posterior = (
            log_component_emissions - log_emissions[:, :, None]
        )
        component_posterior = np.exp(log_component_posterior)
        component_posterior = np.nan_to_num(
            component_posterior, nan=0.0, posinf=0.0, neginf=0.0
        )
        responsibilities = gamma[:, :, None] * component_posterior
        return log_likelihood, transition_counts, responsibilities

    def _maximization(self, transition_counts, component_counts, first_moments,
                      second_moments):
        allowed = self._initial_transition_matrix() > 0
        updated_transitions = np.zeros_like(self.transmat_)
        for state in range(self.n_states):
            counts = transition_counts[state, allowed[state]]
            counts = counts + self.transition_prior
            total = counts.sum()
            if total <= 0:
                updated_transitions[state] = self.transmat_[state]
            else:
                updated_transitions[state, allowed[state]] = counts / total
        self.transmat_ = updated_transitions

        for state in range(self.n_states):
            mixture = DiagonalGMM(
                self.weights_[state],
                self.means_[state],
                self.covars_[state],
                var_floor=self.var_floor,
            )
            mixture.update_from_sufficient_statistics(
                component_counts[state],
                first_moments[state],
                second_moments[state],
            )
            self.weights_[state] = mixture.weights_
            self.means_[state] = mixture.means_
            self.covars_[state] = mixture.variances_

    def fit(self, observations):
        """Fit emissions and left-to-right transitions using Baum-Welch EM."""
        sequences = self._validate_sequences(observations)
        self.startprob_.fill(0.0)
        self.startprob_[0] = 1.0
        self.transmat_ = self._initial_transition_matrix()
        self._initialize_emissions(sequences)
        current_likelihood = float(sum(self.score(sequence) for sequence in sequences))
        if not np.isfinite(current_likelihood):
            raise FloatingPointError("Initial model has a non-finite log-likelihood")
        self.monitor_ = TrainingMonitor([current_likelihood])

        for _ in range(self.max_iter):
            transition_counts = np.zeros_like(self.transmat_)
            component_counts = np.zeros((self.n_states, self.n_mixes))
            first_moments = np.zeros_like(self.means_)
            second_moments = np.zeros_like(self.means_)

            for sequence in sequences:
                _, transitions, responsibilities = self._expectation(sequence)
                transition_counts += transitions
                component_counts += np.sum(responsibilities, axis=0)
                first_moments += np.einsum(
                    "tsm,tf->smf", responsibilities, sequence
                )
                second_moments += np.einsum(
                    "tsm,tf->smf", responsibilities, np.square(sequence)
                )

            self._maximization(
                transition_counts,
                component_counts,
                first_moments,
                second_moments,
            )

            updated_likelihood = float(
                sum(self.score(sequence) for sequence in sequences)
            )
            if not np.isfinite(updated_likelihood):
                raise FloatingPointError(
                    "Baum-Welch produced a non-finite log-likelihood"
                )
            self.monitor_.history.append(updated_likelihood)
            improvement = updated_likelihood - current_likelihood
            if improvement <= self.tol * (1.0 + abs(current_likelihood)):
                break
            current_likelihood = updated_likelihood

        self.is_fitted_ = True
        return self
