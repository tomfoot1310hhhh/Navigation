from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.random import Generator

from navigation_mpc.connect3 import (
    GameState,
    initial_state,
    is_terminal,
    legal_actions,
    transition,
    winner,
)
from navigation_mpc.learned_planner import (
    load_policy_value_model,
    plan_action_with_model,
)
from navigation_mpc.model import PolicyValueNet


Agent = Callable[[GameState, Generator], int]


@dataclass(frozen=True)
class GameRecord:
    final_state: GameState
    actions: tuple[int, ...]

    @property
    def winning_player(self) -> int:
        result = winner(self.final_state)
        return 0 if result is None else result


@dataclass(frozen=True)
class EvaluationResult:
    learned_wins: int
    random_wins: int
    draws: int

    @property
    def total_games(self) -> int:
        return self.learned_wins + self.random_wins + self.draws


def random_agent(
    state: GameState,
    rng: Generator,
) -> int:
    actions = legal_actions(state)
    return int(rng.choice(actions))


def make_learned_agent(
    model: PolicyValueNet,
    *,
    horizon: int,
    num_particles: int,
    temperature: float,
) -> Agent:
    def choose_action(
        state: GameState,
        rng: Generator,
    ) -> int:
        distribution = plan_action_with_model(
            state,
            model,
            horizon=horizon,
            num_particles=num_particles,
            temperature=temperature,
            rng=rng,
        )

        return distribution.best_action()

    return choose_action


def play_game(
    player_one: Agent,
    player_two: Agent,
    *,
    rng: Generator,
) -> GameRecord:
    state = initial_state()
    actions: list[int] = []

    while not is_terminal(state):
        agent = player_one if state.player == 1 else player_two
        action = agent(state, rng)

        if action not in legal_actions(state):
            raise ValueError(f"agent selected illegal action: {action}")

        actions.append(action)
        state = transition(state, action)

    return GameRecord(
        final_state=state,
        actions=tuple(actions),
    )


def evaluate_against_random(
    model: PolicyValueNet,
    *,
    num_games: int = 20,
    horizon: int = 5,
    num_particles: int = 500,
    temperature: float = 0.3,
    seed: int = 0,
) -> EvaluationResult:
    rng = np.random.default_rng(seed)

    learned_agent = make_learned_agent(
        model,
        horizon=horizon,
        num_particles=num_particles,
        temperature=temperature,
    )

    learned_wins = 0
    random_wins = 0
    draws = 0

    for game_index in range(num_games):
        learned_player = 1 if game_index % 2 == 0 else -1

        if learned_player == 1:
            record = play_game(
                learned_agent,
                random_agent,
                rng=rng,
            )
        else:
            record = play_game(
                random_agent,
                learned_agent,
                rng=rng,
            )

        if record.winning_player == learned_player:
            learned_wins += 1
        elif record.winning_player == 0:
            draws += 1
        else:
            random_wins += 1

    return EvaluationResult(
        learned_wins=learned_wins,
        random_wins=random_wins,
        draws=draws,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="models/policy_value.pt",
    )
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--particles", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    model = load_policy_value_model(args.model)

    result = evaluate_against_random(
        model,
        num_games=args.games,
        horizon=args.horizon,
        num_particles=args.particles,
        temperature=args.temperature,
        seed=args.seed,
    )

    print(f"Games:        {result.total_games}")
    print(f"Learned wins: {result.learned_wins}")
    print(f"Random wins:  {result.random_wins}")
    print(f"Draws:        {result.draws}")
    print(
        "Win rate:     "
        f"{result.learned_wins / result.total_games:.1%}"
    )


if __name__ == "__main__":
    main()