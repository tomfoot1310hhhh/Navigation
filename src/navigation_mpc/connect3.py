from __future__ import annotations

from dataclasses import dataclass


BOARD_SIZE = 3
NUM_CELLS = BOARD_SIZE * BOARD_SIZE

WINNING_LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


@dataclass(frozen=True)
class GameState:
    """3x3 Connect-3 的完整 Markov 状态."""

    board: tuple[int, ...]
    player: int

    def __post_init__(self) -> None:
        if len(self.board) != NUM_CELLS:
            raise ValueError(f"board must contain {NUM_CELLS} cells")

        if any(cell not in (-1, 0, 1) for cell in self.board):
            raise ValueError("board cells must be -1, 0, or 1")

        if self.player not in (-1, 1):
            raise ValueError("player must be -1 or 1")


def initial_state() -> GameState:
    """返回空棋盘，玩家 1 先手."""

    return GameState(
        board=(0,) * NUM_CELLS,
        player=1,
    )


def winner(state: GameState) -> int:
    """返回获胜玩家；没有获胜者时返回 0."""

    for first, second, third in WINNING_LINES:
        value = state.board[first]

        if (
            value != 0
            and value == state.board[second]
            and value == state.board[third]
        ):
            return value

    return 0


def is_terminal(state: GameState) -> bool:
    """胜负已分或棋盘已满时，游戏终止."""

    return winner(state) != 0 or all(cell != 0 for cell in state.board)


def legal_actions(state: GameState) -> tuple[int, ...]:
    """返回当前所有合法落子位置."""

    if is_terminal(state):
        return ()

    return tuple(
        index
        for index, cell in enumerate(state.board)
        if cell == 0
    )


def transition(state: GameState, action: int) -> GameState:
    """执行一步落子并交换当前玩家."""

    if is_terminal(state):
        raise ValueError("cannot act in a terminal state")

    if action < 0 or action >= NUM_CELLS:
        raise ValueError("action is outside the board")

    if state.board[action] != 0:
        raise ValueError("the selected cell is already occupied")

    next_board = list(state.board)
    next_board[action] = state.player

    return GameState(
        board=tuple(next_board),
        player=-state.player,
    )


def reward(
    state: GameState,
    action: int,
    next_state: GameState,
) -> float:
    """返回执行 action 的玩家得到的即时奖励."""

    del action

    winning_player = winner(next_state)

    if winning_player == state.player:
        return 1.0

    if winning_player == -state.player:
        return -1.0

    return 0.0


def outcome_for_player(state: GameState, player: int) -> float:
    """从指定玩家的视角返回最终结果."""

    if not is_terminal(state):
        raise ValueError("outcome is only defined for terminal states")

    winning_player = winner(state)

    if winning_player == player:
        return 1.0

    if winning_player == -player:
        return -1.0

    return 0.0