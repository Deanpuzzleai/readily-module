"""Only affirmative program declarations can narrow a project's policy search."""

import pytest

from readily.project_worker import audience
from readily.scope import eligible


def _audience(text, role="form"):
    docs = {"regulation": ({"role": role}, [text])}
    return audience(docs)


@pytest.mark.parametrize(
    "text",
    [
        "Please pace the assessments.",
        "Administrative procedures for handling complaints",
        "This guidance does not apply to Medi-Cal.",
        "This guidance does not apply to\nMedi-Cal",
        "1. How are OneCare Connect claims handled?",
        "Audience: All other plans except PACE",
        "Program: OneCare and another plan",
        "Program: OneCare\nProgram: PACE",
        "OneCare\nMedi-Cal\nQuestions",
        "SUBMISSION ITEM: APL 29-121: Does not apply to Medi-Cal Managed Care",
        "SUBMISSION ITEM: APL 29-121: Managed care\n1. How do you pace the assessments?",
    ],
)
def test_mentions_exclusions_and_ambiguity_leave_the_search_open(text):
    assert _audience(text) is None


@pytest.mark.parametrize(
    "role, text, expected",
    [
        ("form", "Medi-Cal\n1. Does the plan cover transfers?", "Medi-Cal"),
        ("guide", "OneCare Connect\nAn example mentions OneCare members.", "OneCare Connect"),
        ("form", "Program: pace\n1. Does this apply to OneCare?", "PACE"),
        ("guide", "Audience: ALL ONECARE HEALTH PLANS", "OneCare"),
        ("apl", "TO: ALL MEDI-CAL MANAGED CARE PLANS\nSUBJECT: Transfers", "Medi-Cal"),
        (
            "form",
            "SUBMISSION ITEM: P&P regarding All Plan Letter (APL) 29-121: Transfers\n"
            "and OneCare Connect Managed Care\n☐ APPROVED\n1. Do staff pace the assessments?",
            "OneCare Connect",
        ),
    ],
)
def test_explicit_declarations_identify_a_single_program(role, text, expected):
    assert _audience(text, role) == expected


def test_explicit_fields_must_agree_with_an_otherwise_valid_letter():
    letter = "DATE: March 2, 2025\nALL PLAN LETTER 25-009\nTO: ALL PACE PLANS\nSUBJECT: Transfers"
    assert _audience(letter, "apl") == "PACE"
    assert _audience(letter + "\nProgram: OneCare", "apl") is None


def test_every_regulatory_document_must_agree_and_policy_text_does_not_vote():
    docs = {
        "policy": ({"role": "policy"}, ["PACE"]),
        "form": ({"role": "form"}, ["OneCare"]),
        "guide": ({"role": "guide"}, ["Program: ONECARE"]),
    }
    assert audience(docs) == "OneCare"
    docs["guide"] = ({"role": "guide"}, ["Program: PACE"])
    assert audience(docs) is None
    docs["guide"] = ({"role": "guide"}, ["General requirements"])
    assert audience(docs) is None


def test_only_confirmed_cover_mismatches_are_excluded():
    assert eligible({"programs": ["ONECARE  connect"]}, "OneCare Connect")
    assert eligible({"programs": ["PACE", "Medi-Cal"]}, "medi-cal")
    assert not eligible({"programs": ["ONECARE"]}, "OneCare Connect")
    assert not eligible({"programs": ["PACE", "OneCare"]}, "Medi-Cal")
    assert eligible({"programs": ["PACE"]}, "Unrecognized")
    for markings in ([], ["Other"], ["PACE", "unreadable"]):
        assert eligible({"programs": markings}, "Medi-Cal")
