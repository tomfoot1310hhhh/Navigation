from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def canonicalize_boards(
    boards: torch.Tensor,
    players: torch.Tensor,
) -> torch.Tensor:
    """
    把棋盘转换成“当前行动玩家”的视角。

    当前玩家的棋子永远表示为 +1，
    对手的棋子永远表示为 -1。
    """
    return boards.float() * players.float().unsqueeze(1)


class PolicyValueNet(nn.Module):
    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        
        self.trunk = nn.Sequential(
            nn.Linear(9, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        self.policy_head = nn.Linear(hidden_size, 9)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        boards: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(boards)

        policy_logits = self.policy_head(features)
        values = torch.tanh(self.value_head(features)).squeeze(1)

        return policy_logits, values


def policy_value_loss(
    policy_logits: torch.Tensor,
    predicted_values: torch.Tensor,
    policy_targets: torch.Tensor,
    outcome_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    log_probabilities = F.log_softmax(policy_logits, dim=1)

    policy_loss = -(
        policy_targets * log_probabilities
    ).sum(dim=1).mean()

    value_loss = F.mse_loss(
        predicted_values,
        outcome_targets.float(),
    )

    total_loss = policy_loss + value_loss

    return total_loss, policy_loss, value_loss