import torch

from navigation_mpc.model import (
    PolicyValueNet,
    canonicalize_boards,
    policy_value_loss,
)


def test_model_returns_policy_and_value_outputs() -> None:
    model = PolicyValueNet(hidden_size=16)

    boards = torch.zeros((3, 9))
    policy_logits, values = model(boards)

    assert policy_logits.shape == (3, 9)
    assert values.shape == (3,)
    assert torch.all(values >= -1.0)
    assert torch.all(values <= 1.0)


def test_policy_value_loss_can_backpropagate() -> None:
    model = PolicyValueNet(hidden_size=16)

    boards = torch.tensor(
        [
            [1, 0, 0, 0, -1, 0, 0, 0, 0],
            [-1, 0, 1, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    players = torch.tensor([1, -1])

    canonical_boards = canonicalize_boards(boards, players)
    policy_logits, predicted_values = model(canonical_boards)

    policy_targets = torch.tensor(
        [
            [0.0, 0.5, 0.2, 0.1, 0.0, 0.1, 0.05, 0.05, 0.0],
            [0.0, 0.2, 0.0, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1],
        ],
        dtype=torch.float32,
    )
    outcome_targets = torch.tensor([1.0, -1.0])

    total_loss, policy_loss, value_loss = policy_value_loss(
        policy_logits,
        predicted_values,
        policy_targets,
        outcome_targets,
    )

    total_loss.backward()

    assert torch.isfinite(total_loss)
    assert policy_loss.item() > 0
    assert value_loss.item() >= 0
    assert any(parameter.grad is not None for parameter in model.parameters())