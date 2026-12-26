"""Workouts sent by the owner's openGym server: the signature check and the shape that is stored.

openGym POSTs every finished workout to /hooks/opengym (the route is in api_v1.py), signed with the secret it
shows once when the webhook is added. Payload: openGym's docs/INTEGRATIONS.md, version 1.
"""
import hashlib
import hmac
import re
import time
from datetime import date, datetime
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, BeforeValidator, Field

MAX_SKEW = 300   # seconds a signature stays good: a recorded delivery cannot be replayed later
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def signature_ok(key: str, header: str, raw: bytes) -> bool:
    """`t=<unix>,v1=<hex>`: HMAC-SHA256 of "<t>.<raw body>"."""
    parts = dict(p.strip().split("=", 1) for p in header.split(",") if "=" in p)
    t, given = parts.get("t", ""), parts.get("v1", "")
    if not (key and re.fullmatch(r"[0-9]{1,12}", t) and given.isascii()):
        return False
    if abs(time.time() - int(t)) > MAX_SKEW:
        return False
    want = hmac.new(key.encode(), t.encode() + b"." + raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(want, given)


def _clean(v):
    """No control characters, and no half emoji: openGym cuts long text by UTF-16 unit, and Postgres refuses the half."""
    return _CONTROL.sub(" ", v).encode("utf-8", "ignore").decode().strip() if isinstance(v, str) else v


Text = Annotated[str, BeforeValidator(_clean), Field(max_length=80)]
Num = Annotated[float, Field(ge=-1000, le=100000, allow_inf_nan=False)]   # an assisted lift can be negative


# Unknown fields are dropped, not refused: a newer openGym may add some.
class Side(BaseModel):
    weight: Optional[Num] = None
    reps: Optional[Num] = None
    seconds: Optional[Num] = None
    minutes: Optional[Num] = None
    speedKmh: Optional[Num] = None
    distanceKm: Optional[Num] = None
    incline: Optional[Num] = None
    rpe: Optional[Num] = None
    rir: Optional[Num] = None


class Sides(BaseModel):
    left: Side
    right: Side


class WorkoutSet(Side):
    warmup: Optional[bool] = None
    sides: Optional[Sides] = None


class Exercise(BaseModel):
    name: Text
    sets: list[WorkoutSet] = Field(max_length=50)


class Record(BaseModel):
    name: Text


class Workout(BaseModel):
    id: Annotated[str, BeforeValidator(_clean), Field(min_length=1, max_length=80)]
    name: Optional[Text] = None
    date: date
    startedAt: Optional[datetime] = None
    endedAt: Optional[datetime] = None
    durationMin: Optional[Num] = None
    unit: Literal["kg", "lb"]
    exercises: list[Exercise] = Field(max_length=60)
    records: list[Record] = Field(default_factory=list, max_length=60)
    note: Optional[Annotated[str, BeforeValidator(_clean), Field(max_length=500)]] = None

    def stored(self) -> dict:
        return self.model_dump(mode="json", exclude={"id", "date"}, exclude_none=True)


def set_text(s: dict) -> str:
    """One set for a spreadsheet cell: "80 x 5, RIR 2", "20 min, 10 km/h", "L 10 x 8 / R 10 x 7"."""
    if s.get("sides"):
        return f"L {set_text(s['sides']['left'])} / R {set_text(s['sides']['right'])}"
    parts = []
    if "reps" in s:
        parts.append(f"{s['weight']:g} x {s['reps']:g}" if "weight" in s else f"{s['reps']:g} reps")
    elif "weight" in s:
        parts.append(f"{s['weight']:g}")
    parts += [f"{s[k]:g} {unit}" for k, unit in (("seconds", "s"), ("minutes", "min"), ("distanceKm", "km"),
                                               ("speedKmh", "km/h"), ("incline", "% incline")) if k in s]
    parts += [f"{k.upper()} {s[k]:g}" for k in ("rpe", "rir") if k in s]
    return ", ".join(parts) + (" (warm-up)" if s.get("warmup") else "")
