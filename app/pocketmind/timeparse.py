"""Understand times like 'in 10 minutes' or 'next monday at 6pm'."""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
            "forty five": 45, "sixty": 60}
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTH = "|".join(_MONTHS + [m[:3] for m in _MONTHS] + ["sept"])
_NUMBER = r"\d+(?:\.\d+)?|" + "|".join(sorted(_NUMBERS, key=len, reverse=True))


def _month_number(word: str) -> int:
    return next(i for i, m in enumerate(_MONTHS, 1) if m.startswith(word[:3]))


class _Text:
    """Search the message and cut out each time phrase that was understood."""

    def __init__(self, text):
        self.rest = text

    def take(self, pattern):
        match = re.search(pattern, self.rest, re.IGNORECASE)
        if match:
            self.rest = self.rest[: match.start()] + " " + self.rest[match.end() :]
        return match


def parse_date(text: str, today: date) -> tuple[date | None, str]:
    t = _Text(text)
    found = None
    try:
        if t.take(r"\b(on )?day after tomorrow\b"):
            found = today + timedelta(days=2)
        elif t.take(r"\btomorrow\b"):
            found = today + timedelta(days=1)
        elif t.take(r"\byesterday\b"):
            found = today - timedelta(days=1)
        elif t.take(r"\btoday\b"):
            found = today
        elif m := t.take(r"\b(?:on )?(\d{4})-(\d{1,2})-(\d{1,2})\b"):
            found = date(int(m[1]), int(m[2]), int(m[3]))
        elif m := t.take(rf"\b(?:on )?(?:the )?(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?({_MONTH})\b(?:,? (\d{{4}}))?"):
            found = date(int(m[3] or today.year), _month_number(m[2].lower()), int(m[1]))
            if not m[3] and found < today:
                found = found.replace(year=today.year + 1)
        elif m := t.take(rf"\b(?:on )?({_MONTH}) (?:the )?(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,? (\d{{4}}))?"):
            found = date(int(m[3] or today.year), _month_number(m[1].lower()), int(m[2]))
            if not m[3] and found < today:
                found = found.replace(year=today.year + 1)
        elif m := t.take(rf"\b(?:on |(next|this|coming) )?({'|'.join(_DAYS)})\b"):
            ahead = (_DAYS.index(m[2].lower()) - today.weekday()) % 7
            if ahead == 0 and (m[1] or "").lower() != "this":
                ahead = 7
            found = today + timedelta(days=ahead)
    except ValueError:  # impossible dates such as 31 February
        return None, text
    return found, " ".join(t.rest.split())


def parse_when(text: str, now: datetime) -> tuple[datetime | None, str]:
    """Return (moment, the message without the time words)."""
    t = _Text(text)
    if t.take(r"\b(?:in|after) half an? hour\b"):
        return now + timedelta(minutes=30), _tidy(t.rest)
    relative = t.take(rf"\b(?:in|after) ({_NUMBER}) ?(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?)\b")
    if relative:
        word = relative[1].lower()
        amount = _NUMBERS.get(word) or float(word)
        unit = relative[2].lower()
        seconds = (1 if unit.startswith("s") else 60 if unit.startswith("mi") else 3600 if unit.startswith("h")
                   else 86400 if unit.startswith("d") else 604800 if unit.startswith("w") else 2592000)
        try:
            return now + timedelta(seconds=amount * seconds), _tidy(t.rest)
        except OverflowError:
            return None, text

    tonight = t.take(r"\btonight\b")
    day, rest = parse_date(t.rest, now.date())
    t = _Text(rest)
    hour = minute = None
    loose_hour = False
    if m := t.take(r"\b(?:at )?(\d{1,2}):(\d{2}) ?(a\.?m\.?|p\.?m\.?)?(?![\w])"):
        hour, minute, half = int(m[1]), int(m[2]), (m[3] or "").lower()
    elif m := t.take(r"\b(?:at )?(\d{1,2}) ?(a\.?m\.?|p\.?m\.?)(?![\w])"):
        hour, minute, half = int(m[1]), 0, m[2].lower()
    elif t.take(r"\b(?:at )?noon\b"):
        hour, minute, half = 12, 0, ""
    elif t.take(r"\b(?:at )?midnight\b"):
        hour, minute, half = 0, 0, ""
    elif m := t.take(r"\bat (\d{1,2})(?: o'?clock)?\b"):
        hour, minute, half = int(m[1]), 0, ""
        loose_hour = 1 <= hour <= 11
    else:
        half = ""
    part = t.take(r"\b(?:in the |this )?(morning|afternoon|evening|night)\b")
    if hour is not None:
        if half.startswith("p") and hour < 12:
            hour += 12
        elif half.startswith("a") and hour == 12:
            hour = 0
        elif part and part[1].lower() != "morning" and hour < 12:
            hour += 12
        loose_hour = loose_hour and not part
        if hour > 23 or minute > 59:
            return None, text
    elif part:
        hour, minute = {"morning": 9, "afternoon": 15, "evening": 18, "night": 21}[part[1].lower()], 0
    elif tonight:
        hour, minute = 21, 0
    if tonight and hour is not None and hour < 12:
        hour += 12

    if day is None and hour is None:
        return None, text
    explicit_day = day is not None or tonight is not None
    moment = datetime.combine(day or now.date(), datetime.min.time()).replace(
        hour=9 if hour is None else hour, minute=minute or 0)
    if loose_hour and moment <= now and moment + timedelta(hours=12) > now:
        moment += timedelta(hours=12)  # "at 6" said in the afternoon means 6 pm
    elif not explicit_day and moment <= now:
        moment += timedelta(days=1)
    return moment, _tidy(t.rest)


def _tidy(text: str) -> str:
    text = " ".join(text.split())
    text = re.sub(r"^(please )?(remind me|set (a )?reminder|reminder)\b[\s:,\-]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(to|that|about|for)\b\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\b(on|at|by|in)$", "", text, flags=re.IGNORECASE)
    return text.strip(" ,.-:")


def friendly(moment: datetime, now: datetime) -> str:
    days = (moment.date() - now.date()).days
    day = "today" if days == 0 else "tomorrow" if days == 1 else moment.strftime("%A, %d %B %Y")
    return f"{day} at {moment.strftime('%I:%M %p').lstrip('0')}"
