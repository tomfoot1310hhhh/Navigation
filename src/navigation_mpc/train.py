from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from navigation_mpc.model import (
    PolicyValueNet,
    canonicalize_boards,
    policy_value_loss,
)
from navigation_mpc.training_data import SelfPlayDataset


def train_model(
    dataset: SelfPlayDataset,
    *,
    epochs: int = 200,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_size: int = 64,
    seed: int = 0,
    model: PolicyValueNet | None = None,
) -> tuple[PolicyValueNet, list[float]]:
    torch.manual_seed(seed)

    boards = torch.from_numpy(dataset.boards).float()
    players = torch.from_numpy(dataset.players).float()
    policy_targets = torch.from_numpy(dataset.policy_targets).float()
    outcome_targets = torch.from_numpy(dataset.outcomes).float()

    canonical_boards = canonicalize_boards(boards, players)

    torch_dataset = TensorDataset(
        canonical_boards,
        policy_targets,
        outcome_targets,
    )

    generator = torch.Generator().manual_seed(seed)

    loader = DataLoader(
        torch_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    #model = PolicyValueNet(hidden_size=hidden_size)
    if model is None:
        model = PolicyValueNet(hidden_size=hidden_size)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    history: list[float] = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        number_seen = 0

        for batch_boards, batch_policies, batch_outcomes in loader:
            optimizer.zero_grad()

            policy_logits, predicted_values = model(batch_boards)

            total_loss, _, _ = policy_value_loss(
                policy_logits,
                predicted_values,
                batch_policies,
                batch_outcomes,
            )

            total_loss.backward()
            optimizer.step()

            batch_size_actual = batch_boards.shape[0]
            epoch_loss += total_loss.item() * batch_size_actual
            number_seen += batch_size_actual

        history.append(epoch_loss / number_seen)

    return model, history


def save_model(
    model: PolicyValueNet,
    output_path: str | Path,
    *,
    hidden_size: int,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "hidden_size": hidden_size,
            "model_state_dict": model.state_dict(),
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="data/self_play.npz",
    )
    parser.add_argument(
        "--output",
        default="models/policy_value.pt",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    dataset = SelfPlayDataset.load(args.dataset)

    model, history = train_model(
        dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_size=args.hidden_size,
        seed=args.seed,
    )

    save_model(
        model,
        args.output,
        hidden_size=args.hidden_size,
    )

    print(f"Training examples: {dataset.number_of_examples}")
    print(f"Initial loss: {history[0]:.4f}")
    print(f"Final loss:   {history[-1]:.4f}")
    print(f"Saved model: {args.output}")


if __name__ == "__main__":
    main()