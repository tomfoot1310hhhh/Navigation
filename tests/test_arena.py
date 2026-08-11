import numpy as np

from navigation_mpc.arena import (
    evaluate_against_random,
    make_learned_agent,
    play_game,
    random_agent,
)
from navigation_mpc.connect3 import is_terminal
from navigation_mpc.model import PolicyValueNet


def test_learned_agent_finishes_a_legal_game() -> None:
    model = PolicyValueNet(hidden_size=16)
    rng = np.random.default_rng(5)

    learned_agent = make_learned_agent(
        model,
        horizon=3,
        num_particles=100,
        temperature=0.3,
    )

    record = play_game(
        learned_agent,
        random_agent,
        rng=rng,
    )

    assert is_terminal(record.final_state)
    assert 5 <= len(record.actions) <= 9
    assert len(set(record.actions)) == len(record.actions)


def test_evaluation_counts_every_game() -> None:
    model = PolicyValueNet(hidden_size=16)

    result = evaluate_against_random(
        model,
        num_games=4,
        horizon=3,
        num_particles=50,
        seed=7,
    )

    assert result.total_games == 4