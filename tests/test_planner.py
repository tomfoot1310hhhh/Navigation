import numpy as np

from navigation_mpc.connect3 import GameState
from navigation_mpc.planner import plan_action


def test_planner_prefers_an_immediate_winning_move() -> None:
    # 当前玩家 1 可以在位置 2 落子，完成顶部横向连三。
    state = GameState(
        board=(
            1, 1, 0,
            -1, -1, 0,
            0, 0, 0,
        ),
        player=1,
    )

    result = plan_action(
        state,
        rng=np.random.default_rng(7),
        horizon=1,
        num_particles=2_000,
        temperature=0.1,
    )

    assert result.best_action() == 2
    assert result.probability(2) > 0.9