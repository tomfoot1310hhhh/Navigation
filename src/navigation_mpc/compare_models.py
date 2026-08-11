from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from navigation_mpc.arena import make_learned_agent, play_game
from navigation_mpc.learned_planner import load_policy_value_model
from navigation_mpc.model import PolicyValueNet


@dataclass(frozen=True)
class ComparisonResult:
    new_wins: int
    old_wins: int
    draws: int

    @property
    def total_games(self) -> int:
        return self.new_wins + self.old_wins + self.draws


def compare_models(
    old_model: PolicyValueNet,
    new_model: PolicyValueNet,
    *,
    num_games: int,
    horizon: int,
    num_particles: int,
    temperature: float,
    seed: int,
) -> ComparisonResult:
    rng = np.random.default_rng(seed)

    old_agent = make_learned_agent(
        old_model,
        horizon=horizon,
        num_particles=num_particles,
        temperature=temperature,
    )
    new_agent = make_learned_agent(
        new_model,
        horizon=horizon,
        num_particles=num_particles,
        temperature=temperature,
    )

    new_wins = 0
    old_wins = 0
    draws = 0

    for game_index in range(num_games):
        new_player = 1 if game_index % 2 == 0 else -1

        if new_player == 1:
            record = play_game(
                new_agent,
                old_agent,
                rng=rng,
            )
        else:
            record = play_game(
                old_agent,
                new_agent,
                rng=rng,
            )

        if record.winning_player == new_player:
            new_wins += 1
        elif record.winning_player == 0:
            draws += 1
        else:
            old_wins += 1

    return ComparisonResult(
        new_wins=new_wins,
        old_wins=old_wins,
        draws=draws,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--old",
        default="models/policy_value.pt",
    )
    parser.add_argument(
        "--new",
        default="models/policy_value_next.pt",
    )
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--particles", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=10)

    args = parser.parse_args()

    old_model = load_policy_value_model(args.old)
    new_model = load_policy_value_model(args.new)

    result = compare_models(
        old_model,
        new_model,
        num_games=args.games,
        horizon=args.horizon,
        num_particles=args.particles,
        temperature=args.temperature,
        seed=args.seed,
    )

    decisive_games = result.new_wins + result.old_wins

    print(f"Games:    {result.total_games}")
    print(f"New wins: {result.new_wins}")
    print(f"Old wins: {result.old_wins}")
    print(f"Draws:    {result.draws}")

    if decisive_games > 0:
        print(
            "New decisive win rate: "
            f"{result.new_wins / decisive_games:.1%}"
        )


if __name__ == "__main__":
    main()