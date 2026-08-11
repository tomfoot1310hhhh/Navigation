from navigation_mpc.connect3 import initial_state
from navigation_mpc.human_play import choose_human_action


def test_human_action_retries_until_input_is_legal() -> None:
    responses = iter(["hello", "9", "4"])
    messages: list[str] = []

    action = choose_human_action(
        initial_state(),
        input_function=lambda _: next(responses),
        output_function=messages.append,
    )

    assert action == 4
    assert len(messages) == 2