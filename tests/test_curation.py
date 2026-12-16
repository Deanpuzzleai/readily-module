"""Curation may change prominence only. All source evidence remains available."""

from copy import deepcopy

from readily.curation import curate, reference_ranges, sections


def item(*passages, checks=("File the annual report.", "Notify the council.")):
    return dict(
        number=1,
        question="Does the P&P state that the organization must file a report and notify the council?",
        checks=[dict(id=f"c{i}", text=c) for i, c in enumerate(checks)],
        warnings=["Check wording."],
        evidence=[
            dict(id=f"a.{i}", page=i + 1, code="A", quote=q, role=role, checks=[f"c{n}"])
            for i, (q, role, n) in enumerate(passages)
        ],
    )


def test_curation_never_replaces_or_duplicates_underlying_evidence():
    original = item(
        ("Revised date: 12/24/2026", "relevant", 0),
        ("Officials must file the annual report.", "relevant", 0),
        ("Officials must file the annual\nreport.", "relevant", 0),
        ("All participants must notify the council.", "relevant", 1),
        ("No participant shall notify the council unless authorized.", "qualification", 1),
        ("An analyst's independent search result.", "lead", 1),
    )
    before = deepcopy(original)
    updated = curate(original)
    assert before == original and updated == curate(updated)
    c = updated.pop("curation")
    assert updated == original and set(c) == {"primary", "exceptions", "groups", "title", "labels"}
    assert set(c["primary"]) == {"a.1", "a.3"}
    assert c["exceptions"] == ["a.4"]
    assert c["labels"]["a.4"].startswith("No participant shall")
    assert set(c["labels"]) == {p["id"] for p in original["evidence"]}


def test_short_negated_clauses_are_not_hidden_by_similar_relevant_wording():
    c = curate(
        item(
            ("File the annual report.", "relevant", 0),
            ("Do not file the annual report.", "qualification", 0),
        )
    )["curation"]
    assert c["primary"] == ["a.0"] and c["exceptions"] == ["a.1"]
    assert c["labels"]["a.1"].startswith("Do not")


def test_bibliography_spans_pages_but_duties_and_exceptions_stay_visible():
    text = "Annual report template\nAuthors must file a report.\nExcept during an appeal.\nIII. POLICY\nAnnual report template"
    refs = reference_ranges(
        [("a", 1, "II. REFERENCE(S)\nA. Prior guidance"), ("a", 2, text), ("b", 1, text)]
    )
    row = item(
        ("Annual report template", "relevant", 0),
        ("Authors must file a report.", "relevant", 0),
        ("Except during an appeal.", "qualification", 0),
        ("Annual report template", "relevant", 0),
    )
    for i, p in enumerate(row["evidence"]):
        start = text.rfind(p["quote"]) if i == 3 else text.find(p["quote"])
        p.update(document="a", page=2, start=start, end=start + len(p["quote"]))
    preview = curate(row, refs)["curation"]
    assert preview["references"] == ["a.0"]
    assert "a.1" in preview["primary"] and "a.3" in preview["primary"]
    assert preview["exceptions"] == ["a.2"]
    assert ("b", 1) not in refs


def test_compound_list_groups_retained_in_source_order():
    checks = [
        f"The organization must {action} the {subject}."
        for subject in ("training manual", "privacy register", "response log", "appeals form")
        for action in ("provide", "include")
    ]
    result = curate(item(checks=checks))["curation"]
    assert [g["label"] for g in result["groups"]] == [
        "Training manual",
        "Privacy register",
        "Response log",
        "Appeals form",
    ]
    assert [cid for g in result["groups"] for cid in g["checks"]] == [
        f"c{i}" for i in range(len(checks))
    ]
    assert result["primary"] == result["exceptions"] == []


def test_duration_prefix_keeps_time_unit_and_ellipses_mark_truncation():
    row = item()
    row["question"] = (
        "The organization must ensure that a decision to approve or not approve a claim occurs as soon as feasible "
        "and within seven (7) calendar days of receipt of a complete file."
    )
    c = curate(row)["curation"]
    assert "7 calendar days" in c["title"] and "not approve" in c["title"]
    assert c["title"].endswith("…") and len(c["title"]) <= 90
    assert len(c["groups"]) == 2


def test_physical_pages_use_verified_contents_and_ignore_numbered_list_entries():
    pages = [
        "Contents\nI. Enrollment ..........2\nII. Notice ..........4",
        "2\nI. ENROLLMENT\nApplications must be retained.",
        "1. Initial applications\nApplicants must submit a form.",
        "4\nII. NOTICE",
        "Send a copy to the applicant.",
    ]
    assert sections(pages) == {
        1: "Overview",
        2: "I. Enrollment",
        3: "I. Enrollment",
        4: "II. Notice",
        5: "II. Notice",
    }
    assert sections(["PART 1 • SCOPE\nText.", "Continuation.", "PART 2 • REPORTING"]) == {
        1: "PART 1 • SCOPE",
        2: "PART 1 • SCOPE",
        3: "PART 2 • REPORTING",
    }
    assert sections([]) == {}
