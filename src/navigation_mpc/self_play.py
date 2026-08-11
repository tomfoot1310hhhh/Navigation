from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from navigation_mpc.connect3 import (
    GameState,
    initial_state,
    is_terminal,
    transition,
    winner,
)
from navigation_mpc.planner import plan_action


@dataclass(frozen=True)
class SelfPlayResult:
    """一局自我对弈的完整记录."""

    states: tuple[GameState, ...]
    actions: tuple[int, ...]

    @property
    def final_state(self) -> GameState:
        return self.states[-1]

    @property
    def winning_player(self) -> int:
        return winner(self.final_state)


def run_self_play(
    *,
    seed: int = 0,
    horizon: int = 5,
    num_particles: int = 2_000,
    temperature: float = 0.2,
) -> SelfPlayResult:
    """让两个对称的 SMC-RHC 玩家完成一局游戏."""

    rng = np.random.default_rng(seed)
    state = initial_state()

    states = [state]
    actions: list[int] = []

    while not is_terminal(state):
        distribution = plan_action(
            state,
            rng=rng,
            horizon=horizon,
            num_particles=num_particles,
            temperature=temperature,
        )

        action = distribution.best_action()
        state = transition(state, action)

        actions.append(action)
        states.append(state)

    return SelfPlayResult(
        states=tuple(states),
        actions=tuple(actions),
    )


def render_board(state: GameState) -> str:
    """把棋盘转换成终端可读文本."""

    symbols = {
        1: "X",
        -1: "O",
        0: ".",
    }

    rows = []

    for start in range(0, len(state.board), 3):
        row = state.board[start : start + 3]
        rows.append(" ".join(symbols[cell] for cell in row))

    return "\n".join(rows)


def main() -> None:
    result = run_self_play()

    print("Actions:", result.actions)
    print()
    print(render_board(result.final_state))
    print()

    if result.winning_player == 1:
        print("Winner: X")
    elif result.winning_player == -1:
        print("Winner: O")
    else:
        print("Result: draw")


if __name__ == "__main__":
    main()