from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Generic, Hashable, TypeVar, cast

import numpy as np
from numpy.random import Generator


StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT", bound=Hashable)


@dataclass(frozen=True)
class ActionDistribution(Generic[ActionT]):
    """SMC 对当前第一步动作产生的经验概率分布."""

    actions: tuple[ActionT, ...]
    weights: np.ndarray

    def best_action(self) -> ActionT:
        """返回概率质量最大的动作."""
        index = int(np.argmax(self.weights))
        return self.actions[index]

    def probability(self, action: ActionT) -> float:
        """返回某个动作拥有的总概率质量."""
        for candidate, weight in zip(self.actions, self.weights, strict=True):
            if candidate == action:
                return float(weight)
        return 0.0


def normalize_log_weights(log_weights: np.ndarray) -> np.ndarray:
    """稳定地把 log-weights 归一化为和为 1 的概率."""

    values = np.asarray(log_weights, dtype=float)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("log_weights must be a non-empty one-dimensional array")

    maximum = float(np.max(values))
    if not np.isfinite(maximum):
        raise ValueError("log_weights must contain at least one finite value")

    weights = np.exp(values - maximum)
    total = float(np.sum(weights))

    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("weights cannot be normalized")

    return weights / total


def effective_sample_size(weights: np.ndarray) -> float:
    """计算 ESS；越小表示权重越集中在少数粒子上."""

    values = np.asarray(weights, dtype=float)
    return float(1.0 / np.sum(values**2))


def smc_rhc(
    initial_state: StateT,
    sample_action: Callable[[StateT, Generator], ActionT],
    transition: Callable[[StateT, ActionT, Generator], StateT],
    reward: Callable[[StateT, ActionT, StateT], float],
    value: Callable[[StateT], float],
    *,
    horizon: int,
    num_particles: int,
    temperature: float,
    rng: Generator,
    discount: float = 1.0,
    resample_threshold: float = 0.5,
    is_terminal: Callable[[StateT], bool] | None = None,
) -> ActionDistribution[ActionT]:
    """使用 Sequential Monte Carlo 近似下一步的改进动作分布."""

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if num_particles <= 0:
        raise ValueError("num_particles must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not 0.0 <= discount <= 1.0:
        raise ValueError("discount must be between 0 and 1")
    if not 0.0 <= resample_threshold <= 1.0:
        raise ValueError("resample_threshold must be between 0 and 1")
    if is_terminal is not None and is_terminal(initial_state):
        raise ValueError("initial_state must not be terminal")

    states = [initial_state for _ in range(num_particles)]
    root_actions: list[ActionT | None] = [None] * num_particles
    log_weights = np.zeros(num_particles, dtype=float)

    for depth in range(horizon):
        for particle_index in range(num_particles):
            state = states[particle_index]

            if is_terminal is not None and is_terminal(state):
                continue

            action = sample_action(state, rng)
            next_state = transition(state, action, rng)

            advantage = (
                reward(state, action, next_state)
                + discount * value(next_state)
                - value(state)
            )

            if not np.isfinite(advantage):
                raise ValueError("advantage must be finite")

            log_weights[particle_index] += advantage / temperature
            states[particle_index] = next_state

            if depth == 0:
                root_actions[particle_index] = action

        weights = normalize_log_weights(log_weights)
        ess = effective_sample_size(weights)

        should_resample = (
            depth < horizon - 1
            and ess < resample_threshold * num_particles
        )

        if should_resample:
            ancestors = rng.choice(
                num_particles,
                size=num_particles,
                replace=True,
                p=weights,
            )

            states = [states[int(index)] for index in ancestors]
            root_actions = [root_actions[int(index)] for index in ancestors]

            # 旧权重已经转化成粒子的复制次数，所以重置为零；
            # log-weight = 0 等价于普通 weight = 1。
            log_weights = np.zeros(num_particles, dtype=float)

    particle_weights = normalize_log_weights(log_weights)

    # 多条轨迹可能拥有相同的第一步动作，因此合并它们的权重。
    action_weights: dict[ActionT, float] = defaultdict(float)

    for action, weight in zip(root_actions, particle_weights, strict=True):
        if action is None:
            raise RuntimeError("a particle did not receive a root action")

        typed_action = cast(ActionT, action)
        action_weights[typed_action] += float(weight)

    actions = tuple(action_weights.keys())
    weights = np.array(
        [action_weights[action] for action in actions],
        dtype=float,
    )
    weights /= np.sum(weights)

    return ActionDistribution(actions=actions, weights=weights)