import numpy as np
import pytest

from navigation_mpc.connect3 import GameState
from navigation_mpc.learned_planner import (
    learned_action_probabilities,
    learned_value_for_player,
)
from navigation_mpc.model import PolicyValueNet


def test_learned_policy_masks_illegal_actions() -> None:
    model = PolicyValueNet(hidden_size=16)

    state = GameState(
        board=(
            1, 0, -1,
            0, 1, 0,
            0, 0, 0,
        ),
        player=-1,
    )

    probabilities = learned_action_probabilities(model, state)

    assert probabilities.shape == (9,)
    assert probabilities[0] == 0.0
    assert probabilities[2] == 0.0
    assert probabilities[4] == 0.0
    assert probabilities.sum() == pytest.approx(1.0)


def test_learned_value_is_converted_to_root_player_view() -> None:
    model = PolicyValueNet(hidden_size=16)

    state = GameState(
        board=(
            1, 0, 0,
            0, -1, 0,
            0, 0, 0,
        ),
        player=1,
    )

    player_one_value = learned_value_for_player(model, 1)(state)
    player_two_value = learned_value_for_player(model, -1)(state)

    assert np.isfinite(player_one_value)
    assert player_two_value == pytest.approx(-player_one_value)