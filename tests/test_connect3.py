import pytest

from navigation_mpc.connect3 import (
    initial_state,
    is_terminal,
    legal_actions,
    outcome_for_player,
    transition,
    winner,
)


def test_player_one_can_win_across_top_row() -> None:
    state = initial_state()

    # 玩家 1: 0, 1, 2
    # 玩家 -1: 3, 4
    for action in (0, 3, 1, 4, 2):
        state = transition(state, action)

    assert winner(state) == 1
    assert is_terminal(state)
    assert legal_actions(state) == ()
    assert outcome_for_player(state, 1) == 1.0
    assert outcome_for_player(state, -1) == -1.0


def test_occupied_cell_cannot_be_selected_twice() -> None:
    state = initial_state()
    state = transition(state, 4)

    with pytest.raises(ValueError, match="already occupied"):
        transition(state, 4)