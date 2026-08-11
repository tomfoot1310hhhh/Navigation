from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from numpy.random import Generator

from navigation_mpc.connect3 import (
    GameState,
    is_terminal,
    legal_actions,
    transition,
)
from navigation_mpc.model import PolicyValueNet, canonicalize_boards
from navigation_mpc.planner import reward_for_player
from navigation_mpc.smc_rhc import ActionDistribution, smc_rhc


def load_policy_value_model(
    checkpoint_path: str | Path,
) -> PolicyValueNet:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    hidden_size = int(checkpoint["hidden_size"])

    model = PolicyValueNet(hidden_size=hidden_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def learned_action_probabilities(
    model: PolicyValueNet,
    state: GameState,
) -> np.ndarray:
    actions = legal_actions(state)

    if not actions:
        raise ValueError("terminal state has no legal actions")

    boards = torch.tensor(
        [state.board],
        dtype=torch.float32,
    )
    players = torch.tensor(
        [state.player],
        dtype=torch.float32,
    )

    canonical_boards = canonicalize_boards(boards, players)

    with torch.no_grad():
        policy_logits, _ = model(canonical_boards)

    logits = policy_logits[0]

    masked_logits = torch.full_like(
        logits,
        float("-inf"),
    )
    masked_logits[list(actions)] = logits[list(actions)]

    probabilities = torch.softmax(masked_logits, dim=0)

    return probabilities.cpu().numpy()


def learned_action_sampler(
    model: PolicyValueNet,
) -> Callable[[GameState, Generator], int]:
    def sample_action(
        state: GameState,
        rng: Generator,
    ) -> int:
        probabilities = learned_action_probabilities(model, state)

        return int(
            rng.choice(
                np.arange(9),
                p=probabilities,
            )
        )

    return sample_action


def learned_value_for_player(
    model: PolicyValueNet,
    root_player: int,
) -> Callable[[GameState], float]:
    def value(state: GameState) -> float:
        # Terminal reward 已经由 reward() 处理，避免重复计算。
        if is_terminal(state):
            return 0.0

        boards = torch.tensor(
            [state.board],
            dtype=torch.float32,
        )
        players = torch.tensor(
            [state.player],
            dtype=torch.float32,
        )

        canonical_boards = canonicalize_boards(boards, players)

        with torch.no_grad():
            _, predicted_value = model(canonical_boards)

        current_player_value = float(predicted_value.item())

        if state.player == root_player:
            return current_player_value

        return -current_player_value

    return value


def model_transition(
    state: GameState,
    action: int,
    rng: Generator,
) -> GameState:
    del rng
    return transition(state, action)


def plan_action_with_model(
    state: GameState,
    model: PolicyValueNet,
    *,
    horizon: int = 5,
    num_particles: int = 500,
    temperature: float = 0.3,
    rng: Generator,
) -> ActionDistribution[int]:
    root_player = state.player

    return smc_rhc(
        initial_state=state,
        sample_action=learned_action_sampler(model),
        transition=model_transition,
        reward=reward_for_player(root_player),
        value=learned_value_for_player(model, root_player),
        horizon=horizon,
        num_particles=num_particles,
        temperature=temperature,
        rng=rng,
        is_terminal=is_terminal,
    )