from operia.issue_date_benchmark import date_roles, select_issue_date


def row(text, y=0):
    return [{"text": word, "box": [42*i, y, 42*i+38, y+12]} for i, word in enumerate(text.split())]


def test_emission_overrides_selected_due_date_using_value_evidence():
    roles = list(date_roles(row("Issue date: 23/09/2026 Due date: 2026-10-04")))
    issue, due = roles
    assert issue["box"] == [84, 0, 122, 12]
    assert select_issue_date((due["value"], due["box"]), roles) == ("2026-09-23", issue["box"])


def test_conflicting_and_ambiguous_issue_dates_abstain():
    for tokens in (
        row("Issue date: 08/09/2026"),
        row("Invoice date: 2026-09-23") + row("Issued on: 2026-09-24", 60),
    ):
        assert select_issue_date(("2026-09-23", [0, 0, 50, 12]), list(date_roles(tokens))) == (None, None)


def test_due_date_rejection_requires_spatial_evidence():
    roles = list(date_roles(row("Due date: 2026-10-04")))
    assert select_issue_date(("2026-10-04", roles[0]["box"]), roles) == (None, None)
    elsewhere = ("2026-10-04", [0, 50, 50, 62])
    assert select_issue_date(elsewhere, roles) == elsewhere


def test_legacy_date_without_explicit_role_is_preserved():
    roles = list(date_roles(row("Date: 2026-09-23")))
    kept = ("2026-09-23", [42, 0, 80, 12])
    assert select_issue_date(kept, roles) == kept
