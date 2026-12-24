"""Which weekday the app should be measuring itself against."""

from __future__ import annotations

from datetime import date

import pytest

from yap.core.metrics.trading_calendar import (
    last_business_day,
    previous_business_day,
)

# 2026-09-07 is a Monday, so this week runs Mon 7th to Sun 13th.
MONDAY = date(2026, 9, 7)
TUESDAY = date(2026, 9, 8)
WEDNESDAY = date(2026, 9, 9)
FRIDAY = date(2026, 9, 11)
SATURDAY = date(2026, 9, 12)
SUNDAY = date(2026, 9, 13)


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (MONDAY, MONDAY),
        (TUESDAY, TUESDAY),
        (WEDNESDAY, WEDNESDAY),
        (SATURDAY, FRIDAY),
        (SUNDAY, FRIDAY),
    ],
)
def test_last_business_day_counts_today(today: date, expected: date) -> None:
    """A weekday is its own last business day; a weekend falls back to Friday."""
    assert last_business_day(today) == expected


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (MONDAY, date(2026, 9, 4)),  # the Friday before
        (TUESDAY, MONDAY),
        (WEDNESDAY, TUESDAY),
        (SATURDAY, FRIDAY),
        (SUNDAY, FRIDAY),
    ],
)
def test_previous_business_day_does_not_count_today(
    today: date, expected: date
) -> None:
    """Today's close does not exist yet, so today is never the answer."""
    assert previous_business_day(today) == expected


def test_the_two_differ_only_on_a_weekday() -> None:
    assert last_business_day(WEDNESDAY) != previous_business_day(WEDNESDAY)
    assert last_business_day(SUNDAY) == previous_business_day(SUNDAY)
