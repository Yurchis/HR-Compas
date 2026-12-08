"""The chat's feedback commands: only "/up" and "/down" as a word are ratings."""

from __future__ import annotations

import pytest

from hr_compass.cli.agentic_command import parse_feedback


@pytest.mark.parametrize("line, expected", [
    ("/up", ("up", "")),
    ("/down", ("down", "")),
    ("/down Занадто довго. Коротше.", ("down", "Занадто довго. Коротше.")),
    ("/down\tтабуляція", ("down", "табуляція")),
    ("/update the form?", None),
    ("/download it", None),
    ("/down: too long", None),
    ("як подати заявку?", None),
])
def test_only_up_and_down_as_a_word_are_feedback(line, expected):
    assert parse_feedback(line) == expected
