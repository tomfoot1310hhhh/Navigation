import torch

from navigation_mpc.iteration import run_training_iteration
from navigation_mpc.model import PolicyValueNet


def test_training_iteration_updates_existing_model() -> None:
    model = PolicyValueNet(hidden_size=16)

    parameters_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    next_model, dataset, history = run_training_iteration(
        model,
        num_games=2,
        horizon=3,
        num_particles=50,
        temperature=0.5,
        epochs=3,
        batch_size=16,
        learning_rate=1e-3,
        seed=4,
    )

    parameters_changed = any(
        not torch.equal(
            parameters_before[name],
            parameter.detach(),
        )
        for name, parameter in next_model.named_parameters()
    )

    assert dataset.number_of_examples >= 10
    assert len(history) == 3
    assert parameters_changed