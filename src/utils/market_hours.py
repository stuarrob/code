"""Exchange-hours helper for the execution pre-flight check.

Two venues matter: the US exchanges, where the US-listed ETFs being migrated
out trade, and the London Stock Exchange, where the policy's UCITS funds
trade. Regular sessions, Monday to Friday, in each venue's own time zone:

  - US:  09:30-16:00 America/New_York
  - LSE: 08:00-16:30 Europe/London

Both venues are open together only from 09:30 to 11:30 New York time (14:30 to
16:30 London), outside the weeks when the US and UK clocks change on different
dates. A migration that sells US ETFs and buys UCITS funds in one run needs
that overlap.

Deliberately simple: exchange holidays and early closes are NOT modelled; on
those days the check says "open" when the venue is closed. The applet shows
this caveat next to the banner. A limit order sent while a venue is closed
waits for its next session.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")

VENUE_US = "US"
VENUE_LSE = "LSE"

# venue -> (time zone, session open, session close), local wall time.
SESSIONS: dict[str, tuple[ZoneInfo, time, time]] = {
    VENUE_US: (ET, time(9, 30), time(16, 0)),
    VENUE_LSE: (LONDON, time(8, 0), time(16, 30)),
}


@dataclass(frozen=True)
class MarketState:
    """Whether one venue's regular session is in progress.

    Attributes:
        venue: ``"US"`` or ``"LSE"``.
        is_open: True during the regular session on a weekday.
        now_local: the evaluation time, in the venue's time zone.
        next_open: the next session open (== now if currently open).
        next_close: the next session close after ``now_local``.
        minutes_to_open: whole minutes until ``next_open`` (0 when open).
    """
    venue: str
    is_open: bool
    now_local: datetime
    next_open: datetime
    next_close: datetime
    minutes_to_open: int


def _next_weekday_at(dt: datetime, t: time) -> datetime:
    """First weekday occurrence of wall-time `t` at or after `dt`."""
    candidate = dt.replace(hour=t.hour, minute=t.minute,
                           second=0, microsecond=0)
    if candidate < dt:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:  # Sat=5, Sun=6
        candidate += timedelta(days=1)
    return candidate


def market_state(venue: str, now: datetime | None = None) -> MarketState:
    """Classify a moment against one venue's regular session.

    Args:
        venue: a key of :data:`SESSIONS` (``"US"`` or ``"LSE"``).
        now: optional aware datetime (any tz). Defaults to the current time.

    Returns:
        MarketState in the venue's time zone. Holidays are not modelled.

    Raises:
        KeyError: unknown venue.
    """
    tz, open_t, close_t = SESSIONS[venue]
    now = now.astimezone(tz) if now is not None else datetime.now(tz)
    is_open = now.weekday() < 5 and open_t <= now.time() < close_t

    if is_open:
        next_open = now
        next_close = now.replace(hour=close_t.hour, minute=close_t.minute,
                                 second=0, microsecond=0)
        minutes = 0
    else:
        next_open = _next_weekday_at(now, open_t)
        next_close = next_open.replace(hour=close_t.hour, minute=close_t.minute)
        minutes = max(0, int((next_open - now).total_seconds() // 60))

    return MarketState(
        venue=venue, is_open=is_open, now_local=now,
        next_open=next_open, next_close=next_close,
        minutes_to_open=minutes,
    )
