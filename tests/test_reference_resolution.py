"""Cross-reference expansion uses only the attached regulatory text."""

from readily.regulatory_context import resolve


def parse(question, *pages):
    return resolve(
        question,
        [dict(id="base", text=question)],
        [dict(page=i, quote=p) for i, p in enumerate(pages, 1)],
        7,
    )


def test_numbered_list_keeps_source_and_continuation_across_pages():
    checks, context, issues = parse(
        "Does the policy include the three listed notices?",
        "Notices include the following\n1) Proof of receipt.\n2) The written reply must arrive",
        "Page 2\nwithin 10 days.\n3) An appeal form.\nB. Separate topic\nOther material.",
    )
    assert not issues and context
    assert [c["text"] for c in checks] == [
        "Does the policy include the three listed notices?",
        "Proof of receipt.",
        "The written reply must arrive within 10 days.",
        "An appeal form.",
    ]
    assert checks[2]["sourcePages"] == [1, 2]


def test_expansion_is_additive_even_for_unfamiliar_actions_and_implicit_limits():
    for question in (
        "Is subcontracting the two listed repairs prohibited?",
        "May outside firms handle the two enumerated repairs?",
        "Only in an emergency may crews outsource the 2 items on this page.",
    ):
        checks, _, issues = parse(question, "1. Rewiring\n2. Painting")
        assert not issues
        assert checks[0] == dict(id="base", text=question)
        assert [c["text"] for c in checks[1:]] == ["Rewiring", "Painting"]


def test_list_preserves_qualification_alongside_expanded_checks():
    question = "Does the plan use the 2 listed routes unless a caller opts out?"
    checks, _, issues = parse(question, "1. Mail\n2. Text")
    assert not issues
    assert [c["text"] for c in checks] == [question, "Mail", "Text"]


def test_disagreeing_or_ambiguous_sources_stay_open():
    question = "Does the plan include the two listed notices?"
    for src in (
        "",
        "1) First\n3) Third",
        "1) First\n2) Second\n3) Third",
        "1) First\n2) Second\n1) Other\n2) Another",
    ):
        checks, _, warnings = parse(question, src)
        assert warnings and checks == [dict(id="base", text=question)]


def test_count_in_original_question_alone_never_becomes_letter_text():
    checks, context, issues = parse("Do the four listed conditions apply?")
    assert issues and len(checks) == 1 and not context
    checks, _, issues = parse("Is the program timely?", "1) Access\n2) Contact")
    assert not issues and len(checks) == 1
