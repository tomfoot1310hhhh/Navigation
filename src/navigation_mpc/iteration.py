from __future__ import annotations

import argparse

import numpy as np
from numpy.random import Generator

from navigation_mpc.connect3 import (
    initial_state,
    is_terminal,
    outcome_for_player,
    transition,
)
from navigation_mpc.learned_planner import (
    load_policy_value_model,
    plan_action_with_model,
)
from navigation_mpc.model import PolicyValueNet
from navigation_mpc.self_play import (
    SelfPlayResult,
    TrainingExample,
    dense_policy_target,
)
from navigation_mpc.train import save_model, train_model
from navigation_mpc.training_data import (
    SelfPlayDataset,
    examples_to_dataset,
)


def run_learned_self_play(
    model: PolicyValueNet,
    *,
    rng: Generator,
    horizon: int,
    num_particles: int,
    temperature: float,
) -> SelfPlayResult:
    state = initial_state()

    states = []
    actions = []
    pending_examples = []

    while not is_terminal(state):
        distribution = plan_action_with_model(
            state,
            model,
            horizon=horizon,
            num_particles=num_particles,
            temperature=temperature,
            rng=rng,
        )

        policy_target = dense_policy_target(
            distribution.actions,
            distribution.weights,
        )

        states.append(state)
        pending_examples.append((state, policy_target))

        action = distribution.best_action()
        actions.append(action)

        state = transition(state, action)

    examples = tuple(
        TrainingExample(
            state=example_state,
            policy_target=policy_target,
            outcome=outcome_for_player(
                state,
                example_state.player,
            ),
        )
        for example_state, policy_target in pending_examples
    )

    return SelfPlayResult(
        states=tuple(states),
        actions=tuple(actions),
        examples=examples,
    )


def generate_learned_self_play_dataset(
    model: PolicyValueNet,
    *,
    num_games: int,
    horizon: int,
    num_particles: int,
    temperature: float,
    seed: int,
) -> SelfPlayDataset:
    rng = np.random.default_rng(seed)
    all_examples = []

    for _ in range(num_games):
        result = run_learned_self_play(
            model,
            rng=rng,
            horizon=horizon,
            num_particles=num_particles,
            temperature=temperature,
        )

        all_examples.extend(result.examples)

    return examples_to_dataset(all_examples)


def run_training_iteration(
    model: PolicyValueNet,
    *,
    num_games: int,
    horizon: int,
    num_particles: int,
    temperature: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[PolicyValueNet, SelfPlayDataset, list[float]]:
    dataset = generate_learned_self_play_dataset(
        model,
        num_games=num_games,
        horizon=horizon,
        num_particles=num_particles,
        temperature=temperature,
        seed=seed,
    )

    trained_model, history = train_model(
        dataset,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        model=model,
    )

    return trained_model, dataset, history


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="models/policy_value.pt",
    )
    parser.add_argument(
        "--output",
        default="models/policy_value_next.pt",
    )
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--particles", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)

    args = parser.parse_args()

    model = load_policy_value_model(args.model)

    next_model, dataset, history = run_training_iteration(
        model,
        num_games=args.games,
        horizon=args.horizon,
        num_particles=args.particles,
        temperature=args.temperature,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )

    save_model(
        next_model,
        args.output,
        hidden_size=next_model.hidden_size,
    )

    print(f"Generated examples: {dataset.number_of_examples}")
    print(f"Initial loss:       {history[0]:.4f}")
    print(f"Final loss:         {history[-1]:.4f}")
    print(f"Saved next model:   {args.output}")


if __name__ == "__main__":
    main()