"""Leakage-safe, group-aware evaluation splits.

The feature store emits one row per map, while the statistical unit is a
series (and, for a tournament comparison, an entire tournament).  This
module keeps that distinction in one place so Model Lab, the legacy
backtester, and hyper-parameter search cannot silently drift apart.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np

from stratcast.core.clock import ensure_utc, parse_utc

GroupLevel = Literal["series", "tournament"]


def _as_utc(value: Any, fallback: datetime | None = None) -> datetime:
    if isinstance(value, datetime):
        return ensure_utc(value)
    if value is not None:
        return parse_utc(str(value))
    if fallback is not None:
        return fallback
    return datetime.min.replace(tzinfo=UTC)


def _label_for(row: Mapping[str, Any]) -> str | None:
    for key in ("visibility_label", "publication_label", "data_label", "label"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


@dataclass(frozen=True, slots=True)
class EvaluationSplit:
    """Indices for one chronological train/calibration/evaluation split.

    Indices always refer to the caller's original metadata sequence.  A
    split can be returned with ``degraded=True`` for small historical data;
    callers can then report the reason instead of silently changing the
    statistical protocol.
    """

    train_idx: tuple[int, ...]
    calibration_idx: tuple[int, ...]
    eval_idx: tuple[int, ...]
    group_level: GroupLevel
    train_group_ids: tuple[str, ...]
    calibration_group_ids: tuple[str, ...]
    eval_group_ids: tuple[str, ...]
    purge_hours: int
    degraded: bool = False
    degradation_reasons: tuple[str, ...] = ()
    visibility_labels: Mapping[str, tuple[str, ...]] | None = None

    @property
    def n_train(self) -> int:
        return len(self.train_idx)

    @property
    def n_calibration(self) -> int:
        return len(self.calibration_idx)

    @property
    def n_eval(self) -> int:
        return len(self.eval_idx)

    @property
    def holdout_ids(self) -> tuple[int, ...]:
        return self.eval_idx

    def as_dict(self) -> dict[str, Any]:
        return {
            "group_level": self.group_level,
            "train_samples": self.n_train,
            "calibration_samples": self.n_calibration,
            "eval_samples": self.n_eval,
            "train_group_ids": list(self.train_group_ids),
            "calibration_group_ids": list(self.calibration_group_ids),
            "eval_group_ids": list(self.eval_group_ids),
            "purge_hours": self.purge_hours,
            "degraded": self.degraded,
            "degradation_reasons": list(self.degradation_reasons),
            "visibility_labels": (
                {k: list(v) for k, v in self.visibility_labels.items()}
                if self.visibility_labels is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class _Group:
    group_id: str
    indices: tuple[int, ...]
    start: datetime
    end: datetime
    latest_published: datetime

    @property
    def effective_end(self) -> datetime:
        return max(self.end, self.latest_published)


class EvaluationSplitter:
    """Build deterministic group-aware splits with a real time purge.

    ``group_level='series'`` keeps both sides of a match together.  The
    default ``'tournament'`` additionally prevents a tournament being split
    between train/calibration/evaluation, which is the safer comparison
    protocol for model promotion.

    ``visibility_labels`` is optional because historical rows do not all
    carry a label.  When supplied, each split role only accepts rows whose
    publication label belongs to that role's allow-list.  Publication time
    checks remain mandatory regardless of labels.
    """

    def __init__(
        self,
        *,
        group_level: GroupLevel = "tournament",
        purge_hours: int = 24,
        min_train_rows: int = 40,
        min_calibration_rows: int = 20,
        min_eval_rows: int = 1,
        visibility_labels: Mapping[str, Collection[str]] | None = None,
    ) -> None:
        if group_level not in ("series", "tournament"):
            raise ValueError("group_level must be 'series' or 'tournament'")
        if purge_hours < 0:
            raise ValueError("purge_hours must be non-negative")
        self.group_level = group_level
        self.purge_hours = int(purge_hours)
        self.min_train_rows = max(0, int(min_train_rows))
        self.min_calibration_rows = max(0, int(min_calibration_rows))
        self.min_eval_rows = max(0, int(min_eval_rows))
        self.visibility_labels = {
            str(role): tuple(sorted({str(label) for label in labels}))
            for role, labels in (visibility_labels or {}).items()
        }

    def _groups(
        self,
        meta: Sequence[Mapping[str, Any]],
        *,
        as_of_utc: datetime | None = None,
    ) -> list[_Group]:
        as_of = ensure_utc(as_of_utc) if as_of_utc is not None else None
        buckets: dict[str, list[int]] = {}
        for idx, row in enumerate(meta):
            scheduled = _as_utc(row.get("scheduled_at_utc"))
            if as_of is not None and scheduled > as_of:
                continue
            raw = row.get("series_id") if self.group_level == "series" else row.get("tournament_id")
            group_id = str(raw or row.get("series_id") or row.get("tournament_id") or f"row:{idx}")
            buckets.setdefault(group_id, []).append(idx)

        groups: list[_Group] = []
        for group_id, indices in buckets.items():
            starts = [_as_utc(meta[i].get("scheduled_at_utc")) for i in indices]
            published = [
                _as_utc(meta[i].get("published_at_utc"), starts[pos])
                for pos, i in enumerate(indices)
            ]
            groups.append(
                _Group(
                    group_id=group_id,
                    indices=tuple(sorted(indices)),
                    start=min(starts),
                    end=max(starts),
                    latest_published=max(published),
                )
            )
        groups.sort(key=lambda group: (group.start, group.end, group.group_id))
        return groups

    def _visible(self, row: Mapping[str, Any], role: str, cutoff: datetime) -> bool:
        published = _as_utc(row.get("published_at_utc"), _as_utc(row.get("scheduled_at_utc")))
        if published > cutoff:
            return False
        allowed = self.visibility_labels.get(role)
        if not allowed:
            return True
        return _label_for(row) in allowed

    def _role_indices(
        self,
        meta: Sequence[Mapping[str, Any]],
        groups: Sequence[_Group],
        selected: Collection[str],
        *,
        role: str,
        visibility_cutoff: datetime,
    ) -> tuple[int, ...]:
        selected_set = set(selected)
        out: list[int] = []
        for group in groups:
            if group.group_id not in selected_set:
                continue
            # A statistical group is atomic: publication visibility may not
            # silently remove only one map from a series/tournament.
            if all(self._visible(meta[i], role, visibility_cutoff) for i in group.indices):
                out.extend(group.indices)
        return tuple(sorted(out))

    def _degradation(self, train: tuple[int, ...], cal: tuple[int, ...], test: tuple[int, ...]) -> tuple[str, ...]:
        reasons: list[str] = []
        if len(train) < self.min_train_rows:
            reasons.append("INSUFFICIENT_TRAIN_ROWS")
        if len(cal) < self.min_calibration_rows:
            reasons.append("INSUFFICIENT_CALIBRATION_ROWS")
        if len(test) < self.min_eval_rows:
            reasons.append("INSUFFICIENT_EVAL_ROWS")
        return tuple(reasons)

    def _build_split(
        self,
        meta: Sequence[Mapping[str, Any]],
        groups: Sequence[_Group],
        test_group_ids: Sequence[str],
        *,
        calibration_fraction: float,
        rolling_days: int | None,
    ) -> EvaluationSplit:
        test_ids = tuple(test_group_ids)
        test_groups = [group for group in groups if group.group_id in set(test_ids)]
        if not test_groups:
            return EvaluationSplit(
                (),
                (),
                (),
                self.group_level,
                (),
                (),
                (),
                self.purge_hours,
                True,
                ("NO_EVAL_GROUPS",),
                self.visibility_labels,
            )
        test_start = min(group.start for group in test_groups)
        purge = timedelta(hours=self.purge_hours)
        eligible_before_test = [
            group for group in groups if group.effective_end <= test_start - purge and group.group_id not in test_ids
        ]
        if eligible_before_test:
            desired_cal = max(1, int(np.ceil(len(eligible_before_test) * calibration_fraction)))
            cal_groups = eligible_before_test[-desired_cal:]
        else:
            cal_groups = []
        cal_ids = tuple(group.group_id for group in cal_groups)
        cal_start = min((group.start for group in cal_groups), default=test_start)
        train_groups = [
            group
            for group in groups
            if group.effective_end <= cal_start - purge and group.group_id not in set(test_ids) and group.group_id not in set(cal_ids)
        ]
        if rolling_days is not None and train_groups:
            train_cut = cal_start - timedelta(days=max(0, rolling_days))
            train_groups = [group for group in train_groups if group.start >= train_cut]
        train_ids = tuple(group.group_id for group in train_groups)

        # The cutoffs are deliberately the wall-clock boundary before the
        # next role.  A delayed publication therefore cannot enter an older
        # role merely because its scheduled time is earlier.
        train_cutoff = cal_start - purge
        cal_cutoff = test_start - purge
        train_idx = self._role_indices(meta, groups, train_ids, role="train", visibility_cutoff=train_cutoff)
        cal_idx = self._role_indices(meta, groups, cal_ids, role="calibration", visibility_cutoff=cal_cutoff)
        eval_idx = self._role_indices(
            meta,
            groups,
            test_ids,
            role="evaluation",
            visibility_cutoff=datetime.max.replace(tzinfo=UTC),
        )
        reasons = self._degradation(train_idx, cal_idx, eval_idx)
        return EvaluationSplit(
            train_idx=train_idx,
            calibration_idx=cal_idx,
            eval_idx=eval_idx,
            group_level=self.group_level,
            train_group_ids=train_ids,
            calibration_group_ids=cal_ids,
            eval_group_ids=test_ids,
            purge_hours=self.purge_hours,
            degraded=bool(reasons),
            degradation_reasons=reasons,
            visibility_labels=self.visibility_labels,
        )

    def single_oos(
        self,
        meta: Sequence[Mapping[str, Any]],
        *,
        as_of_utc: datetime | None = None,
        holdout_fraction: float = 0.15,
        calibration_fraction: float = 0.15,
        fixed_holdout_group_ids: Collection[str] | None = None,
        rolling_days: int | None = None,
    ) -> EvaluationSplit:
        """Return one fixed OOS holdout shared by every model candidate."""
        if not 0.0 < holdout_fraction < 1.0 or not 0.0 < calibration_fraction < 1.0:
            raise ValueError("holdout_fraction and calibration_fraction must be in (0, 1)")
        groups = self._groups(meta, as_of_utc=as_of_utc)
        if fixed_holdout_group_ids is None:
            target_rows = max(self.min_eval_rows, int(np.ceil(sum(len(g.indices) for g in groups) * holdout_fraction)))
            chosen: list[_Group] = []
            count = 0
            for group in reversed(groups):
                chosen.append(group)
                count += len(group.indices)
                if count >= target_rows:
                    break
            test_ids = tuple(group.group_id for group in reversed(chosen))
        else:
            wanted = set(str(value) for value in fixed_holdout_group_ids)
            test_ids = tuple(group.group_id for group in groups if group.group_id in wanted)
        return self._build_split(
            meta,
            groups,
            test_ids,
            calibration_fraction=calibration_fraction,
            rolling_days=rolling_days,
        )

    def split(
        self,
        meta: Sequence[Mapping[str, Any]],
        *,
        mode: Literal["single_oos", "holdout"] = "single_oos",
        **kwargs: Any,
    ) -> EvaluationSplit:
        """Compatibility alias for callers that request one holdout split."""
        if mode not in ("single_oos", "holdout"):
            raise ValueError("split() only builds a single_oos/holdout split; use walk_forward() for folds")
        return self.single_oos(meta, **kwargs)

    def walk_forward(
        self,
        meta: Sequence[Mapping[str, Any]],
        *,
        n_splits: int = 4,
        as_of_utc: datetime | None = None,
        calibration_fraction: float = 0.15,
        rolling_days: int | None = None,
    ) -> tuple[EvaluationSplit, ...]:
        """Return chronological folds whose evaluation groups never overlap."""
        if n_splits < 1:
            raise ValueError("n_splits must be positive")
        groups = self._groups(meta, as_of_utc=as_of_utc)
        if not groups:
            return ()
        first_eval = min(len(groups) - 1, max(1, int(len(groups) * 0.40)))
        eval_groups = groups[first_eval:]
        blocks = [block for block in np.array_split(np.arange(len(eval_groups)), min(n_splits, len(eval_groups))) if len(block)]
        folds: list[EvaluationSplit] = []
        for block in blocks:
            ids = [eval_groups[int(i)].group_id for i in block]
            folds.append(
                self._build_split(
                    meta,
                    groups,
                    ids,
                    calibration_fraction=calibration_fraction,
                    rolling_days=rolling_days,
                )
            )
        return tuple(folds)

    def split_train_calibration(
        self,
        meta: Sequence[Mapping[str, Any]],
        *,
        as_of_utc: datetime | None = None,
        calibration_fraction: float = 0.15,
        rolling_days: int | None = None,
    ) -> EvaluationSplit:
        """Split a training pool into chronological purged ``(train, calibration)`` groups."""
        if not 0.0 < calibration_fraction < 1.0:
            raise ValueError("calibration_fraction must be in (0, 1)")
        groups = self._groups(meta, as_of_utc=as_of_utc)
        if len(groups) < 2:
            return EvaluationSplit(
                (), (), (), self.group_level, (), (), (), self.purge_hours,
                True, ("INSUFFICIENT_GROUPS",), self.visibility_labels,
            )
        target_cal = max(self.min_calibration_rows, int(np.ceil(sum(len(g.indices) for g in groups) * calibration_fraction)))
        chosen: list[_Group] = []
        count = 0
        for group in reversed(groups):
            chosen.append(group)
            count += len(group.indices)
            if count >= target_cal:
                break
        cal_groups = list(reversed(chosen))
        cal_ids = tuple(g.group_id for g in cal_groups)
        cal_start = min(g.start for g in cal_groups)
        purge = timedelta(hours=self.purge_hours)
        train_groups = [
            g for g in groups
            if g.effective_end <= cal_start - purge and g.group_id not in set(cal_ids)
        ]
        if rolling_days is not None and train_groups:
            train_cut = cal_start - timedelta(days=max(0, rolling_days))
            train_groups = [g for g in train_groups if g.start >= train_cut]
        train_ids = tuple(g.group_id for g in train_groups)
        train_cutoff = cal_start - purge
        cal_cutoff = datetime.max.replace(tzinfo=UTC)
        train_idx = self._role_indices(meta, groups, train_ids, role="train", visibility_cutoff=train_cutoff)
        cal_idx = self._role_indices(meta, groups, cal_ids, role="calibration", visibility_cutoff=cal_cutoff)
        reasons: list[str] = []
        if len(train_idx) < self.min_train_rows:
            reasons.append("INSUFFICIENT_TRAIN_ROWS")
        if len(cal_idx) < self.min_calibration_rows:
            reasons.append("INSUFFICIENT_CALIBRATION_ROWS")
        return EvaluationSplit(
            train_idx=train_idx,
            calibration_idx=cal_idx,
            eval_idx=(),
            group_level=self.group_level,
            train_group_ids=train_ids,
            calibration_group_ids=cal_ids,
            eval_group_ids=(),
            purge_hours=self.purge_hours,
            degraded=bool(reasons),
            degradation_reasons=tuple(reasons),
            visibility_labels=self.visibility_labels,
        )

    def oof_folds(
        self,
        meta: Sequence[Mapping[str, Any]],
        *,
        n_splits: int = 4,
        as_of_utc: datetime | None = None,
    ) -> tuple[EvaluationSplit, ...]:
        """Return chronological purged ``(train -> eval)`` folds for inner OOF stacking."""
        if n_splits < 1:
            raise ValueError("n_splits must be positive")
        groups = self._groups(meta, as_of_utc=as_of_utc)
        if len(groups) < 2:
            return ()
        first_eval = min(len(groups) - 1, max(1, int(len(groups) * 0.30)))
        eval_groups = groups[first_eval:]
        blocks = [b for b in np.array_split(np.arange(len(eval_groups)), min(n_splits, len(eval_groups))) if len(b)]
        purge = timedelta(hours=self.purge_hours)
        folds: list[EvaluationSplit] = []
        for block in blocks:
            test_groups = [eval_groups[int(i)] for i in block]
            test_ids = tuple(g.group_id for g in test_groups)
            test_start = min(g.start for g in test_groups)
            train_groups = [g for g in groups if g.effective_end <= test_start - purge and g.group_id not in set(test_ids)]
            train_ids = tuple(g.group_id for g in train_groups)
            train_idx = self._role_indices(meta, groups, train_ids, role="train", visibility_cutoff=test_start - purge)
            eval_idx = self._role_indices(meta, groups, test_ids, role="evaluation", visibility_cutoff=datetime.max.replace(tzinfo=UTC))
            reasons: list[str] = []
            if len(train_idx) < self.min_train_rows:
                reasons.append("INSUFFICIENT_TRAIN_ROWS")
            if len(eval_idx) < self.min_eval_rows:
                reasons.append("INSUFFICIENT_EVAL_ROWS")
            folds.append(
                EvaluationSplit(
                    train_idx=train_idx,
                    calibration_idx=(),
                    eval_idx=eval_idx,
                    group_level=self.group_level,
                    train_group_ids=train_ids,
                    calibration_group_ids=(),
                    eval_group_ids=test_ids,
                    purge_hours=self.purge_hours,
                    degraded=bool(reasons),
                    degradation_reasons=tuple(reasons),
                    visibility_labels=self.visibility_labels,
                )
            )
        return tuple(folds)


# Short aliases make the contract easy to discover for existing callers.
ChronologicalSplitter = EvaluationSplitter


def split_single_oos(
    meta: Sequence[Mapping[str, Any]],
    **kwargs: Any,
) -> EvaluationSplit:
    """Convenience wrapper using the production tournament-group default."""
    return EvaluationSplitter().single_oos(meta, **kwargs)

