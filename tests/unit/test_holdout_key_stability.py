from __future__ import annotations

from stratcast.services.model_lab_service import ModelLabService


def test_stable_holdout_key_strips_trailing_numeric_index() -> None:
    raw = "liq:X/2026/Y/Stage 1:abc:M1:Inferno:2345"
    assert ModelLabService._stable_holdout_key(raw) == "liq:X/2026/Y/Stage 1:abc:M1:Inferno"

    non_numeric = "liq:X/2026/Y/Stage 1:abc:M1:Inferno"
    assert ModelLabService._stable_holdout_key(non_numeric) == non_numeric

    ids_before = [f"liq:Ev/Stage 1:s1:M1:Dust2:{2345 + i}" for i in range(4)]
    ids_after = [f"liq:Ev/Stage 1:s1:M1:Dust2:{2846 + i}" for i in range(4)]
    assert [ModelLabService._stable_holdout_key(x) for x in ids_before] == [
        ModelLabService._stable_holdout_key(x) for x in ids_after
    ]
