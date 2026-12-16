"""Comparisons may cite linked source clauses without treating them as policy evidence."""

import pytest

from readily.assisted import compare, comparison_payload

QUESTION = "Are notices sent in the required timeframe?"
POLICY = dict(
    id="policy",
    code="PX",
    title="Reservations",
    page=12,
    quote="Send notices within three days of approval.",
    checks=["q"],
    role="relevant",
)
REGULATION = "Send notices within three days of receipt."
PAIR = dict(
    id=1,
    compare=-1,
    kind="difference",
    term="within three days of approval",
    counterpart="within three days of receipt",
)


def source(doc, page, text):
    return dict(id=f"{doc}.{page}", document=doc, role="source", code="BX", page=page, quote=text)


def example(doc="apl_sample"):
    return dict(
        question=QUESTION,
        checks=[dict(id="q", text=QUESTION)],
        source=[
            source("form_sample", 1, QUESTION),
            source(doc, 2, "Send notices promptly."),
            source(
                doc,
                3,
                "Other duties. " + REGULATION.replace("days of", "days\nof") + " See appendix.",
            ),
        ],
        regulatoryContext=[REGULATION, "Send notices promptly."],
    )


@pytest.mark.parametrize("doc", ["apl_sample", "guide_sample"])
def test_specific_clause_anchors_a_difference_absent_from_the_question(doc):
    item = example(doc)
    packet = comparison_payload(item, [POLICY])
    assert packet["regulations"] == [
        [-1, "BX", 3, REGULATION],
        [-2, "BX", 2, "Send notices promptly."],
    ]
    assert len(packet["passages"]) == 1
    assert "See appendix" not in str(packet)
    errors = []
    selected, flags = compare(item, [POLICY], dict(concerns=[PAIR]), errors)
    assert not errors
    assert selected == [dict(POLICY, role="qualification")]
    assert flags == [
        dict(
            sourceId=f"{doc}.3",
            kind="difference",
            reason="Compare “within three days of approval” with “within three days of receipt”.",
            evidence=["policy"],
        )
    ]
    reverse = dict(PAIR, id=-1, compare=1, term=PAIR["counterpart"], counterpart=PAIR["term"])
    assert compare(item, [POLICY], dict(concerns=[reverse, PAIR]), errors) == (selected, flags)


@pytest.mark.parametrize(
    "override",
    [
        dict(compare=-2),
        dict(compare=-99),
        dict(compare=0),
        dict(compare=False),
        dict(id=-1, compare=-2),
        dict(counterpart="See appendix"),
        dict(counterpart="within three weeks of receipt"),
        dict(term="within three days of receipt", counterpart="within three days of approval"),
    ],
)
def test_comparison_rejects_wrong_side_or_wording_outside_the_visible_window(override):
    errors = []
    answer = dict(concerns=[dict(PAIR, **override)])
    assert compare(example(), [POLICY], answer, errors) == ([POLICY], [])
    assert len(errors) == 1


def test_unresolved_duplicate_unlinked_and_policy_sources_cannot_supply_context():
    item = example()
    item["source"].append(source("apl_sample", 4, REGULATION))
    item["source"].append(dict(source("bad", 5, "Extra policy."), role="relevant"))
    item["regulatoryContext"] = [REGULATION, "Unlinked claim.", "Extra policy."]
    assert comparison_payload(item, [POLICY])["regulations"] == []
    assert compare(item, [POLICY], dict(concerns=[PAIR]), []) == ([POLICY], [])


def test_partial_boundary_words_and_unseen_suffix_are_unavailable():
    item = example()
    item["regulatoryContext"] = ["end notices within three days of rece"]
    assert comparison_payload(item, [POLICY])["regulations"] == [
        [-1, "BX", 3, "notices within three days of"]
    ]
    assert compare(item, [POLICY], dict(concerns=[dict(PAIR, counterpart="days of rece")]), []) == (
        [POLICY],
        [],
    )
    long = [" ".join([str(i)] * 1000) for i in range(1, 5)]
    item["source"] = [source("guide_a", i, text) for i, text in enumerate(long, 1)]
    item["regulatoryContext"] = long
    windows = comparison_payload(item, [POLICY])["regulations"]
    assert len(windows) == 3
    assert all(len(entry[-1]) <= 1200 for entry in windows)
