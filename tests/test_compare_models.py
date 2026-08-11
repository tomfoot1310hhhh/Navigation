from navigation_mpc.compare_models import compare_models
from navigation_mpc.model import PolicyValueNet


def test_model_comparison_counts_every_game() -> None:
    old_model = PolicyValueNet(hidden_size=16)
    new_model = PolicyValueNet(hidden_size=16)

    result = compare_models(
        old_model,
        new_model,
        num_games=4,
        horizon=3,
        num_particles=50,
        temperature=0.5,
        seed=9,
    )

    assert result.total_games == 4