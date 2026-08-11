import numpy as np

from navigation_mpc.connect3 import (
    is_terminal,
    outcome_for_player,
)
from navigation_mpc.self_play import run_self_play


def test_two_smc_players_finish_a_legal_game() -> None:
    result = run_self_play(
        seed=11,
        horizon=3,
        num_particles=300,
        temperature=0.3,
    )

    assert is_terminal(result.final_state)
    assert 5 <= len(result.actions) <= 9
    assert len(set(result.actions)) == len(result.actions)
    assert result.winning_player in (-1, 0, 1)


def test_self_play_produces_policy_and_value_targets() -> None:
    result = run_self_play(
        seed=17,
        horizon=3,
        num_particles=300,
        temperature=0.3,
    )

    assert len(result.examples) == len(result.actions)

    for example in result.examples:
        policy = np.asarray(example.policy_target)

        assert policy.shape == (9,)
        assert np.isclose(policy.sum(), 1.0)
        assert np.all(policy >= 0.0)

        # 已经被占据的位置不应获得落子概率。
        for index, cell in enumerate(example.state.board):
            if cell != 0:
                assert policy[index] == 0.0

        expected_outcome = outcome_for_player(
            result.final_state,
            example.state.player,
        )
        assert example.outcome == expected_outcome