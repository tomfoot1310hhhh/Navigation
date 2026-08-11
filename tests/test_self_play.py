from navigation_mpc.connect3 import is_terminal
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