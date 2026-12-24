"""The trading calendar, reduced to the two questions the app actually asks.

Markets publish a close on weekdays, so "which close should exist by now?" is
always "the last weekday". Two callers want it from opposite ends of the same
day: a sync deciding whether today's close is still to be fetched wants today
itself (:func:`last_business_day`), while a page deciding whether what it is
showing is out of date must not count today before the market has shut
(:func:`previous_business_day`).

Holidays are deliberately not modelled: a public holiday makes the app say
*stale* for a day, which is a harmless nudge, while a holiday table would be
one more thing to keep right in six countries.
"""

from __future__ import annotations

from datetime import date, timedelta

#: ``date.weekday()`` of the first day markets are shut.
_SATURDAY = 5


def last_business_day(today: date) -> date:
    """Return the most recent weekday on or before ``today``.

    Monday is itself, Wednesday is itself, and both Saturday and Sunday are the
    Friday before them. This is the day a sync job measures its coverage
    against: today's close is missing until today's close is fetched.
    """
    day = today
    while day.weekday() >= _SATURDAY:
        day -= timedelta(days=1)
    return day


def previous_business_day(today: date) -> date:
    """Return the most recent weekday strictly before ``today``.

    Monday is the Friday before it, Tuesday is Monday, Wednesday is Tuesday,
    and the weekend is Friday. This is the day a *reader* measures freshness
    against: today's close does not exist until the evening, so counting it
    would make every page cry stale every morning.
    """
    return last_business_day(today - timedelta(days=1))
