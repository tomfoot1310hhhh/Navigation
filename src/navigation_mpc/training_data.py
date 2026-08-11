from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from navigation_mpc.self_play import TrainingExample, run_self_play


@dataclass(frozen=True)
class SelfPlayDataset:
    """Policy/value 训练所需的 NumPy 数据."""

    boards: np.ndarray
    players: np.ndarray
    policy_targets: np.ndarray
    outcomes: np.ndarray

    def __post_init__(self) -> None:
        number_of_examples = self.boards.shape[0]

        if self.boards.shape != (number_of_examples, 9):
            raise ValueError("boards must have shape (N, 9)")

        if self.players.shape != (number_of_examples,):
            raise ValueError("players must have shape (N,)")

        if self.policy_targets.shape != (number_of_examples, 9):
            raise ValueError("policy_targets must have shape (N, 9)")

        if self.outcomes.shape != (number_of_examples,):
            raise ValueError("outcomes must have shape (N,)")

        if not np.allclose(self.policy_targets.sum(axis=1), 1.0):
            raise ValueError("every policy target must sum to 1")

    @property
    def number_of_examples(self) -> int:
        return int(self.boards.shape[0])

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            output_path,
            boards=self.boards,
            players=self.players,
            policy_targets=self.policy_targets,
            outcomes=self.outcomes,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SelfPlayDataset":
        with np.load(Path(path)) as data:
            return cls(
                boards=data["boards"].copy(),
                players=data["players"].copy(),
                policy_targets=data["policy_targets"].copy(),
                outcomes=data["outcomes"].copy(),
            )


def examples_to_dataset(
    examples: list[TrainingExample],
) -> SelfPlayDataset:
    if not examples:
        raise ValueError("at least one training example is required")

    boards = np.asarray(
        [example.state.board for example in examples],
        dtype=np.int8,
    )

    players = np.asarray(
        [example.state.player for example in examples],
        dtype=np.int8,
    )

    policy_targets = np.asarray(
        [example.policy_target for example in examples],
        dtype=np.float32,
    )

    outcomes = np.asarray(
        [example.outcome for example in examples],
        dtype=np.float32,
    )

    return SelfPlayDataset(
        boards=boards,
        players=players,
        policy_targets=policy_targets,
        outcomes=outcomes,
    )


def generate_self_play_dataset(
    *,
    num_games: int,
    seed: int = 0,
    horizon: int = 5,
    num_particles: int = 1_000,
    temperature: float = 0.2,
) -> SelfPlayDataset:
    """运行多局自我对弈并合并所有训练样本."""

    if num_games <= 0:
        raise ValueError("num_games must be positive")

    rng = np.random.default_rng(seed)
    examples: list[TrainingExample] = []

    for _ in range(num_games):
        game_seed = int(
            rng.integers(
                0,
                np.iinfo(np.uint32).max,
            )
        )

        result = run_self_play(
            seed=game_seed,
            horizon=horizon,
            num_particles=num_particles,
            temperature=temperature,
        )

        examples.extend(result.examples)

    return examples_to_dataset(examples)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Connect-3 SMC-RHC self-play data."
    )

    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--particles", type=int, default=1_000)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/self_play.npz"),
    )

    args = parser.parse_args()

    dataset = generate_self_play_dataset(
        num_games=args.games,
        seed=args.seed,
        horizon=args.horizon,
        num_particles=args.particles,
        temperature=args.temperature,
    )

    dataset.save(args.output)

    print(f"Saved {dataset.number_of_examples} examples")
    print(f"Boards: {dataset.boards.shape}")
    print(f"Policy targets: {dataset.policy_targets.shape}")
    print(f"Outcomes: {dataset.outcomes.shape}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()