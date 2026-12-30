"""The setup questions and the link they end in."""
from __future__ import annotations

import itertools

import pytest


def test_every_way_through_the_interview_ends_in_a_link_that_says_the_same(parts):
    handover, _project, words = parts
    seen = 0
    for chosen in itertools.product(*([o["id"] for o in handover.options(field)] for field in handover.FIELDS)):
        answers = dict(zip(handover.FIELDS, chosen, strict=True))
        assert handover.read_code(handover.link_of(answers)) == answers
        seen += 1
    assert seen > 100
    for language in ("en", "de", "fr", "es"):
        answers, asked = {}, 0
        while (step := handover.next_step(answers)) is not None:
            assert handover.interview_text(answers, language).startswith(f"QUESTION {step[0]} of ")
            answers |= {field: handover.options(field)[-1]["id"] for field in step[1]["fields"]}
            asked += 1
        assert asked == len(handover.TREE["steps"])
        assert "#setup=" in handover.interview_text(answers, language)
    assert handover.next_step(handover.with_defaults({"type": "shop"})) is None
    assert handover.with_defaults({}, "fr")["language"] == "fr"  # an owner who speaks French gets a French website
    assert handover.with_defaults({"language": "de"}, "fr")["language"] == "de"
    assert "  - fr: Français (default)" in handover.interview_text({}, "fr")
    for wrong in ({"type": "Anna Muster"}, {"name": "Anna"}):
        with pytest.raises(words.InputError):
            handover.link_of(wrong)
