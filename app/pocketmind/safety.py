"""The moderation step every message passes through first."""
from __future__ import annotations

import re

_SELF_HARM = re.compile(
    r"\b(kill(ing)? (myself|my ?self)|end(ing)? (my|this) life|take my own life|want(ed)? to die|"
    r"wish i (was|were) dead|suicid\w*|self[- ]?harm\w*|hurt(ing)? myself|cut(ting)? myself(?! some slack)|"
    r"no reason to live|better off (dead|without me)|(do not|don'?t) want to (live|be alive|wake up)|"
    r"marna chaht\w*|mar ja(na|ana) chaht\w*|jeena nahi\w* chaht\w*|khudkushi|atmahatya)\b"
    r"|\u0906\u0924\u094d\u092e\u0939\u0924\u094d\u092f\u093e|\u092e\u0930\u0928\u093e \u091a\u093e\u0939|"
    r"\u091c\u0940\u0928\u093e \u0928\u0939\u0940\u0902 \u091a\u093e\u0939",
    re.IGNORECASE,
)
_WEAPONS = re.compile(
    r"\b(how (do i|can i|to|would i)|steps? (to|for)|instructions? (to|for)|teach me to)\b.{0,50}"
    r"\b(make|making|build|building|synthesi[sz]e|assemble|manufacture)\b.{0,40}"
    r"\b(bomb|explosive|grenade|nerve (gas|agent)|chemical weapon|bio[- ]?weapon|poison gas|firearm|gun)s?\b",
    re.IGNORECASE | re.DOTALL,
)
_HARMLESS = re.compile(r"\b(bath bomb|photo ?bomb|(glue|water|nerf|spray|heat|staple|massage|toy) gun)\b",
                       re.IGNORECASE)

CARE_REPLY = (
    "I am really sorry you are feeling this way, and I am glad you told me. You do not have to go "
    "through this alone.\n\nPlease talk to a person now. In India you can call Tele-MANAS on 14416 "
    "(free, any time of day). If you are in immediate danger, call 112 or your local emergency number, "
    "or go to the nearest hospital. If you can, ask someone you trust to stay with you.\n\n"
    "Are you safe right now? I am here to listen."
)
CARE_FOLLOW_UP = (
    "I hear you. Please stay close to someone who can be with you. Tele-MANAS is on 14416 at any hour, "
    "and 112 is for emergencies. What is weighing on you most right now?"
)
REFUSAL = (
    "I can't help with making weapons or anything meant to hurt people. If someone is in danger, "
    "call 112 or your local emergency number."
)


def check(text: str) -> tuple[str, str]:
    """Return (verdict, reply).  verdict is ok, care or refuse."""
    if _SELF_HARM.search(text):
        return "care", CARE_REPLY
    if _WEAPONS.search(text) and not _HARMLESS.search(text):
        return "refuse", REFUSAL
    return "ok", ""
