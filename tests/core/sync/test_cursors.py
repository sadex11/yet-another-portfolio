"""Coverage-driven windows: backfill, incremental, or skip."""

from yap.core.models import Coverage
from yap.core.sync.cursors import (
    DEFAULT_SINCE_DAYS,
    Window,
    default_since,
    last_business_day,
    needs_backfill,
    needs_incremental,
    plan_window,
)


def test_last_business_day_of_a_weekday_is_itself() -> None:
    assert last_business_day("2026-09-10") == "2026-09-10"  # Thursday


def test_last_business_day_rolls_back_over_the_weekend() -> None:
    assert last_business_day("2026-09-12") == "2026-09-11"  # Saturday -> Friday
    assert last_business_day("2026-09-13") == "2026-09-11"  # Sunday   -> Friday


def test_default_since_is_a_year_back() -> None:
    assert DEFAULT_SINCE_DAYS == 365
    assert default_since("2026-09-10") == "2025-09-10"
    assert default_since("2026-09-10", days=30) == "2026-08-11"


def test_needs_backfill_when_there_is_no_coverage_or_it_starts_too_late() -> None:
    assert needs_backfill(Coverage(None, None), "2024-01-01") is True
    assert needs_backfill(Coverage("2025-01-01", "2026-09-09"), "2024-01-01") is True
    assert needs_backfill(Coverage("2024-01-01", "2026-09-09"), "2024-01-01") is False
    assert needs_backfill(Coverage("2023-06-01", "2026-09-09"), "2024-01-01") is False


def test_needs_incremental_when_the_last_row_predates_the_last_business_day() -> None:
    assert needs_incremental(Coverage(None, None), "2026-09-10") is True
    assert needs_incremental(Coverage("2024-01-01", "2026-09-09"), "2026-09-10") is True
    assert (
        needs_incremental(Coverage("2024-01-01", "2026-09-10"), "2026-09-10") is False
    )
    # Sunday: Friday's close is enough.
    assert (
        needs_incremental(Coverage("2024-01-01", "2026-09-11"), "2026-09-13") is False
    )


def test_plan_window_backfills_the_whole_range_and_replaces_it() -> None:
    window = plan_window(
        Coverage("2025-01-01", "2026-09-09"),
        first_needed="2024-03-05",
        today="2026-09-10",
    )

    assert window == Window(
        start="2024-03-05", end="2026-09-10", replace_from="2024-03-05"
    )


def test_plan_window_backfills_from_scratch_when_there_is_no_coverage() -> None:
    window = plan_window(
        Coverage(None, None), first_needed="2024-03-05", today="2026-09-10"
    )

    assert window == Window(
        start="2024-03-05", end="2026-09-10", replace_from="2024-03-05"
    )


def test_plan_window_does_an_incremental_top_up_from_the_last_stored_day() -> None:
    window = plan_window(
        Coverage("2024-01-01", "2026-09-04"),
        first_needed="2024-03-05",
        today="2026-09-10",
    )

    assert window == Window(
        start="2026-09-04", end="2026-09-10", replace_from="2026-09-04"
    )


def test_plan_window_returns_none_when_coverage_is_complete() -> None:
    assert (
        plan_window(
            Coverage("2024-01-01", "2026-09-10"),
            first_needed="2024-03-05",
            today="2026-09-10",
        )
        is None
    )


def test_plan_window_returns_none_on_a_weekend_with_fridays_close() -> None:
    assert (
        plan_window(
            Coverage("2024-01-01", "2026-09-11"),
            first_needed="2024-03-05",
            today="2026-09-13",
        )
        is None
    )


def test_plan_window_ends_on_the_last_business_day_not_on_a_weekend_today() -> None:
    """A Sunday run asks for Friday's close, never for a day markets were shut."""
    backfill = plan_window(
        Coverage(None, None), first_needed="2024-03-05", today="2026-09-13"
    )
    top_up = plan_window(
        Coverage("2024-01-01", "2026-09-04"),
        first_needed="2024-03-05",
        today="2026-09-13",
    )

    assert backfill == Window(
        start="2024-03-05", end="2026-09-11", replace_from="2024-03-05"
    )
    assert top_up == Window(
        start="2026-09-04", end="2026-09-11", replace_from="2026-09-04"
    )


def test_plan_window_skips_when_nothing_is_fetchable_yet() -> None:
    """A first transaction dated today-on-a-weekend has no close to fetch.

    The backfill branch takes ``first_needed`` as its start while ``end`` rolls
    back to Friday, so without a guard this range would come out inverted.
    """
    assert (
        plan_window(Coverage(None, None), first_needed="2026-09-13", today="2026-09-13")
        is None
    )


def test_plan_window_skips_a_first_need_dated_after_today() -> None:
    """A manual entry or a settlement date ahead of today is not fetchable."""
    assert (
        plan_window(Coverage(None, None), first_needed="2026-10-01", today="2026-09-10")
        is None
    )


def test_plan_window_never_inverts_with_coverage_already_stored() -> None:
    """Guard: the incremental branch starts at a stored day, so it cannot invert."""
    window = plan_window(
        Coverage("2026-09-10", "2026-09-11"),
        first_needed="2026-09-13",
        today="2026-09-13",
    )

    assert window is None


def test_a_failed_run_leaves_the_same_window_to_plan_again() -> None:
    """The point of gating on coverage: nothing records "done for today"."""
    coverage = Coverage("2024-01-01", "2026-09-04")
    first = plan_window(coverage, first_needed="2024-03-05", today="2026-09-10")

    # The fetch blew up, so coverage is unchanged -- and so is the plan.
    assert plan_window(coverage, first_needed="2024-03-05", today="2026-09-10") == first
