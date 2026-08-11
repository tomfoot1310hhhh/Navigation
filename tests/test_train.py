import numpy as np

from navigation_mpc.train import train_model
from navigation_mpc.training_data import SelfPlayDataset


def test_training_reduces_loss() -> None:
    boards = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, -1, 0, 0, 0, 0, 0],
            [-1, -1, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )

    players = np.array([1, 1, -1, -1], dtype=np.int64)

    policy_targets = np.array(
        [
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )

    outcomes = np.array([1, 1, 1, -1], dtype=np.float32)

    dataset = SelfPlayDataset(
        boards=boards,
        players=players,
        policy_targets=policy_targets,
        outcomes=outcomes,
    )

    _, history = train_model(
        dataset,
        epochs=50,
        batch_size=4,
        learning_rate=1e-2,
        hidden_size=16,
        seed=3,
    )

    assert len(history) == 50
    assert history[-1] < history[0]