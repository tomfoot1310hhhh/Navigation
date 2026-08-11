import numpy as np

from navigation_mpc.training_data import (
    SelfPlayDataset,
    generate_self_play_dataset,
)


def test_generate_self_play_dataset_has_expected_shapes() -> None:
    dataset = generate_self_play_dataset(
        num_games=2,
        seed=23,
        horizon=2,
        num_particles=100,
        temperature=0.3,
    )

    number_of_examples = dataset.number_of_examples

    assert 10 <= number_of_examples <= 18
    assert dataset.boards.shape == (number_of_examples, 9)
    assert dataset.players.shape == (number_of_examples,)
    assert dataset.policy_targets.shape == (number_of_examples, 9)
    assert dataset.outcomes.shape == (number_of_examples,)

    assert np.allclose(
        dataset.policy_targets.sum(axis=1),
        1.0,
    )
    assert np.all(np.isin(dataset.players, (-1, 1)))
    assert np.all(np.isin(dataset.outcomes, (-1.0, 0.0, 1.0)))


def test_dataset_can_be_saved_and_loaded(tmp_path) -> None:
    dataset = generate_self_play_dataset(
        num_games=1,
        seed=29,
        horizon=2,
        num_particles=100,
        temperature=0.3,
    )

    path = tmp_path / "self_play.npz"
    dataset.save(path)

    loaded = SelfPlayDataset.load(path)

    assert np.array_equal(loaded.boards, dataset.boards)
    assert np.array_equal(loaded.players, dataset.players)
    assert np.allclose(
        loaded.policy_targets,
        dataset.policy_targets,
    )
    assert np.array_equal(loaded.outcomes, dataset.outcomes)