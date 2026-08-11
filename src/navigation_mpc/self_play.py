from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from navigation_mpc.connect3 import (
    NUM_CELLS,
    GameState,
    initial_state,
    is_terminal,
    outcome_for_player,
    transition,
    winner,
)
from navigation_mpc.planner import plan_action


@dataclass(frozen=True)
class TrainingExample:
    """一次决策对应的 policy 和 value 训练目标."""

    state: GameState
    policy_target: tuple[float, ...]
    outcome: float


@dataclass(frozen=True)
class SelfPlayResult:
    """一局自我对弈的完整记录."""

    states: tuple[GameState, ...]
    actions: tuple[int, ...]
    examples: tuple[TrainingExample, ...]

    @property
    def final_state(self) -> GameState:
        return self.states[-1]

    @property
    def winning_player(self) -> int:
        return winner(self.final_state)


def dense_policy_target(
    actions: tuple[int, ...],
    weights: np.ndarray,
) -> tuple[float, ...]:
    """把稀疏动作分布转换成固定长度为 9 的向量."""

    target = np.zeros(NUM_CELLS, dtype=float)

    for action, weight in zip(actions, weights, strict=True):
        target[action] += float(weight)

    total = float(target.sum())

    if total <= 0.0:
        raise ValueError("policy target must have positive probability mass")

    target /= total
    return tuple(float(value) for value in target)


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

    # 在终局结果确定前，先保存 state 和 policy target。
    pending_examples: list[
        tuple[GameState, tuple[float, ...]]
    ] = []

    while not is_terminal(state):
        distribution = plan_action(
            state,
            rng=rng,
            horizon=horizon,
            num_particles=num_particles,
            temperature=temperature,
        )

        policy_target = dense_policy_target(
            distribution.actions,
            distribution.weights,
        )

        pending_examples.append((state, policy_target))

        action = distribution.best_action()
        state = transition(state, action)

        actions.append(action)
        states.append(state)

    # 游戏结束后，才能为每个历史状态填写最终 value target。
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
    print("Training examples:", len(result.examples))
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