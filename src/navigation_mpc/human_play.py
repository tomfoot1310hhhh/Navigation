from __future__ import annotations

import argparse
from typing import Callable

import numpy as np

from navigation_mpc.arena import GameRecord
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
from navigation_mpc.self_play import render_board


InputFunction = Callable[[str], str]
OutputFunction = Callable[[str], None]


def choose_human_action(
    state: GameState,
    *,
    input_function: InputFunction = input,
    output_function: OutputFunction = print,
) -> int:
    legal = legal_actions(state)

    while True:
        raw_action = input_function(
            f"Choose a cell {legal}: "
        )

        try:
            action = int(raw_action)
        except ValueError:
            output_function("Please enter an integer.")
            continue

        if action not in legal:
            output_function(
                f"Cell {action} is not available."
            )
            continue

        return action


def play_human_game(
    model: PolicyValueNet,
    *,
    human_player: int,
    horizon: int,
    num_particles: int,
    temperature: float,
    seed: int,
    input_function: InputFunction = input,
    output_function: OutputFunction = print,
) -> GameRecord:
    if human_player not in (-1, 1):
        raise ValueError("human_player must be 1 or -1")

    rng = np.random.default_rng(seed)
    state = initial_state()
    actions: list[int] = []

    output_function(
        "\nCell numbers:\n"
        "0 1 2\n"
        "3 4 5\n"
        "6 7 8"
    )

    output_function(
        "\nYou are "
        + ("X and move first." if human_player == 1 else "O and move second.")
    )

    while not is_terminal(state):
        output_function("\n" + render_board(state))

        if state.player == human_player:
            action = choose_human_action(
                state,
                input_function=input_function,
                output_function=output_function,
            )
        else:
            output_function("MPC is planning...")

            distribution = plan_action_with_model(
                state,
                model,
                horizon=horizon,
                num_particles=num_particles,
                temperature=temperature,
                rng=rng,
            )

            action = distribution.best_action()

            output_function(
                f"MPC selected cell {action} "
                f"with SMC probability "
                f"{distribution.probability(action):.3f}"
            )

        actions.append(action)
        state = transition(state, action)

    output_function("\nFinal board:")
    output_function(render_board(state))

    winning_player = winner(state)

    if winning_player is None:
        output_function("Result: draw.")
    elif winning_player == human_player:
        output_function("Result: you win!")
    else:
        output_function("Result: MPC wins.")

    return GameRecord(
        final_state=state,
        actions=tuple(actions),
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="models/policy_value.pt",
    )
    parser.add_argument(
        "--human-player",
        type=int,
        choices=(-1, 1),
        default=1,
        help="1 means X/first; -1 means O/second",
    )
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--particles", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=20)

    args = parser.parse_args()

    model = load_policy_value_model(args.model)

    play_human_game(
        model,
        human_player=args.human_player,
        horizon=args.horizon,
        num_particles=args.particles,
        temperature=args.temperature,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()