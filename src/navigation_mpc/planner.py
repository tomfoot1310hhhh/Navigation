from __future__ import annotations

import numpy as np
from numpy.random import Generator

from navigation_mpc.connect3 import (
    WINNING_LINES,
    GameState,
    is_terminal,
    legal_actions,
    transition,
    winner,
)
from navigation_mpc.smc_rhc import ActionDistribution, smc_rhc


def sample_random_legal_action(
    state: GameState,
    rng: Generator,
) -> int:
    """作为第一版 proposal policy，均匀采样合法动作."""

    actions = legal_actions(state)

    if not actions:
        raise ValueError("terminal states have no legal actions")

    index = int(rng.integers(0, len(actions)))
    return actions[index]


def transition_model(
    state: GameState,
    action: int,
    rng: Generator,
) -> GameState:
    """把确定性的游戏模型适配到 SMC 所需接口."""

    del rng
    return transition(state, action)


def zero_value(state: GameState) -> float:
    """第一版暂时不使用学习得到的 value function."""

    del state
    return 0.0

def heuristic_value_for_player(
    player: int,
):
    """创建一个始终从 root player 视角评价棋盘的 value function."""

    if player not in (-1, 1):
        raise ValueError("player must be -1 or 1")

    def value(state: GameState) -> float:
        # 终局结果由 reward 负责，避免 value 重复计算胜负奖励。
        if is_terminal(state):
            return 0.0

        score = 0.0

        for line in WINNING_LINES:
            cells = [state.board[index] for index in line]

            own_count = cells.count(player)
            opponent_count = cells.count(-player)

            # 双方棋子同时存在时，这条线已经不可能连三。
            if own_count > 0 and opponent_count > 0:
                continue

            if own_count == 2:
                score += 0.35
            elif own_count == 1:
                score += 0.05

            if opponent_count == 2:
                score -= 0.45
            elif opponent_count == 1:
                score -= 0.05

        # 中心格通常参与更多获胜线路。
        if state.board[4] == player:
            score += 0.05
        elif state.board[4] == -player:
            score -= 0.05

        # 非终局 value 不应超过真正胜负奖励 ±1。
        return float(np.clip(score, -0.9, 0.9))

    return value


def reward_for_player(
    player: int,
):
    """创建一个始终从 root player 视角评分的奖励函数."""

    def reward(
        state: GameState,
        action: int,
        next_state: GameState,
    ) -> float:
        del state, action

        winning_player = winner(next_state)

        if winning_player == player:
            return 1.0

        if winning_player == -player:
            return -1.0

        return 0.0

    return reward


def plan_action(
    state: GameState,
    *,
    rng: Generator,
    horizon: int = 5,
    num_particles: int = 2_000,
    temperature: float = 0.2,
) -> ActionDistribution[int]:
    """从当前玩家视角运行一次 SMC-RHC."""

    if is_terminal(state):
        raise ValueError("cannot plan from a terminal state")

    remaining_moves = len(legal_actions(state))
    effective_horizon = min(horizon, remaining_moves)

    return smc_rhc(
        initial_state=state,
        sample_action=sample_random_legal_action,
        transition=transition_model,
        reward=reward_for_player(state.player),
        value=heuristic_value_for_player(state.player),
        horizon=effective_horizon,
        num_particles=num_particles,
        temperature=temperature,
        rng=rng,
        is_terminal=is_terminal,
    )