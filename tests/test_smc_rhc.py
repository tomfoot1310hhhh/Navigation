import numpy as np

from navigation_mpc.smc_rhc import normalize_log_weights, smc_rhc


def test_normalize_log_weights_returns_probabilities() -> None:
    log_weights = np.log(np.array([1.0, 2.0, 7.0]))

    weights = normalize_log_weights(log_weights)

    assert np.allclose(weights, [0.1, 0.2, 0.7])
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0.0)


def test_smc_rhc_prefers_the_higher_reward_action() -> None:
    rng = np.random.default_rng(7)

    def sample_action(state: int, rng: np.random.Generator) -> int:
        del state
        return int(rng.integers(0, 2))

    def transition(
        state: int,
        action: int,
        rng: np.random.Generator,
    ) -> int:
        del action, rng
        return state

    def reward(state: int, action: int, next_state: int) -> float:
        del state, next_state
        return float(action)

    def value(state: int) -> float:
        del state
        return 0.0

    result = smc_rhc(
        initial_state=0,
        sample_action=sample_action,
        transition=transition,
        reward=reward,
        value=value,
        horizon=1,
        num_particles=2_000,
        temperature=0.2,
        rng=rng,
    )

    assert np.isclose(result.weights.sum(), 1.0)
    assert result.probability(1) > result.probability(0)
    assert result.best_action() == 1