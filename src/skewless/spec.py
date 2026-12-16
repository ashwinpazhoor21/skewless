"""Load and validate the feature declaration (features.toml).

The declaration is the single source of truth. Both execution plans are
compiled from it (see compile.py); nothing else defines a feature.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

AGGS = ("count", "sum")
ENTITY_COLUMNS = ("card_id", "device_id", "email_domain")
# Raw request fields the model may use. hour_of_day is derived the same way in
# Go and Python: (event_time mod 86400) div 3600. IEEE-CIS times are relative
# offsets, so "hour" there is only an hour of the relative clock.
RAW_INPUTS = ("amount_milli", "hour_of_day", "product_code")
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


class SpecError(ValueError):
    pass


@dataclass(frozen=True)
class Feature:
    name: str
    entity: str
    agg: str
    window_s: int
    bucket_s: int

    @property
    def n_buckets(self) -> int:
        return self.window_s // self.bucket_s


@dataclass(frozen=True)
class Spec:
    order_column: str
    time_column: str
    value_column: str
    allowed_lateness_s: int
    raw_inputs: tuple[str, ...]
    features: tuple[Feature, ...]
    sha256: str

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def model_inputs(self) -> list[str]:
        return list(self.raw_inputs) + self.feature_names

    def groups(self) -> list[tuple[str, int]]:
        """Distinct (entity, bucket_s) pairs; features in a group share bucket state."""
        seen: list[tuple[str, int]] = []
        for f in self.features:
            g = (f.entity, f.bucket_s)
            if g not in seen:
                seen.append(g)
        return seen


def _int(d: dict, key: str, where: str) -> int:
    v = d.get(key)
    if not isinstance(v, int) or isinstance(v, bool):
        raise SpecError(f"{where}: {key} must be an integer")
    return v


def parse(text: str) -> Spec:
    raw = tomllib.loads(text)
    src = raw.get("source") or {}
    if src.get("order_column") != "offset" or src.get("time_column") != "event_time" or src.get("value_column") != "amount_milli":
        raise SpecError("source: this version supports order_column=offset, time_column=event_time, value_column=amount_milli")
    lateness = _int(src, "allowed_lateness_s", "source")
    if lateness < 0:
        raise SpecError("source: allowed_lateness_s must be >= 0")
    raw_inputs = tuple((raw.get("model") or {}).get("raw_inputs", []))
    for r in raw_inputs:
        if r not in RAW_INPUTS:
            raise SpecError(f"model: unknown raw input {r!r}; known: {RAW_INPUTS}")
    feats = []
    names = set()
    for i, f in enumerate(raw.get("feature") or []):
        where = f"feature[{i}]"
        name = f.get("name")
        if not isinstance(name, str) or not _NAME.match(name):
            raise SpecError(f"{where}: name must match {_NAME.pattern}")
        if name in names or name in RAW_INPUTS:
            raise SpecError(f"{where}: duplicate name {name!r}")
        names.add(name)
        if f.get("entity") not in ENTITY_COLUMNS:
            raise SpecError(f"{where}: entity must be one of {ENTITY_COLUMNS}")
        if f.get("agg") not in AGGS:
            raise SpecError(f"{where}: agg must be one of {AGGS}")
        w, b = _int(f, "window_s", where), _int(f, "bucket_s", where)
        if b <= 0 or w <= 0 or w % b:
            raise SpecError(f"{where}: window_s must be a positive multiple of bucket_s")
        extra = set(f) - {"name", "entity", "agg", "window_s", "bucket_s"}
        if extra:
            raise SpecError(f"{where}: unknown keys {sorted(extra)}")
        feats.append(Feature(name, f["entity"], f["agg"], w, b))
    if not feats:
        raise SpecError("no [[feature]] declared")
    return Spec(
        order_column="offset",
        time_column="event_time",
        value_column="amount_milli",
        allowed_lateness_s=lateness,
        raw_inputs=raw_inputs,
        features=tuple(feats),
        sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def load(path: str | Path) -> Spec:
    return parse(Path(path).read_text())
