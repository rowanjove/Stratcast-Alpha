"""Probability calibration methods: Symmetric Beta, Tail Spline, Context Temp, Shrunk Isotonic, Auto-Fine, Beta, Platt, Isotonic."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CALIBRATION_CONTEXT_NAMES: tuple[str, ...] = (
    "ctx_is_bo1",
    "tau_uncertainty",
    "mean_map_zero_sample",
    "mean_cold_start",
    "h2h_has_history",
    "ctx_is_playoffs",
    "ctx_lan_flag",
)

FINE_GRAINED_CALIBRATORS: tuple[str, ...] = (
    "symmetric_spline",
    "context_temp",
    "shrunk_isotonic",
    "auto_fine",
)


class Calibrator(Protocol):
    kind: str

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> Calibrator:
        ...

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        ...


def _clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=np.float64)


def _normalize_weights(sample_weights: np.ndarray | None, n: int) -> np.ndarray:
    if sample_weights is None or len(sample_weights) != n:
        return np.ones(n, dtype=np.float64)
    w = np.maximum(0.0, np.asarray(sample_weights, dtype=np.float64))
    mean_w = float(np.mean(w))
    return w / mean_w if mean_w > 1e-12 else np.ones(n, dtype=np.float64)


def _weighted_bce(y_f: np.ndarray, p_pred: np.ndarray, w: np.ndarray) -> float:
    pred = _clip_probs(p_pred)
    loss = -(y_f * np.log(pred) + (1.0 - y_f) * np.log(1.0 - pred))
    denom = float(np.sum(w))
    return float(np.sum(w * loss) / max(1e-12, denom))


def extract_calibration_context(
    X: np.ndarray | None,
    tau_ab: np.ndarray | None = None,
) -> np.ndarray:
    """
    Extract strictly mirror-invariant calibration context features ``(N, 7)``.
    Every column satisfies ``c(A, B) == c(B, A)`` so context-aware temperature
    scaling preserves exact ``P(A > B) + P(B > A) == 1.0``.
    """
    n = len(X) if X is not None else (len(tau_ab) if tau_ab is not None else 0)
    out = np.zeros((n, len(CALIBRATION_CONTEXT_NAMES)), dtype=np.float64)
    if n == 0:
        return out

    if tau_ab is not None and len(tau_ab) == n:
        out[:, 1] = 1.0 - np.clip(np.asarray(tau_ab, dtype=np.float64), 0.0, 1.0)

    if X is None or X.ndim != 2 or X.shape[1] == 0:
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    from stratcast.models._symmetry import resolve_feature_indices

    d = X.shape[1]
    col_map = resolve_feature_indices(
        d,
        (
            "ctx_is_bo1",
            "unc_map_zero_sample_a",
            "unc_map_zero_sample_b",
            "unc_cold_start_a",
            "unc_cold_start_b",
            "h2h_has_history",
            "ctx_is_playoffs",
            "ctx_lan_flag",
        ),
    )

    def _col(name: str) -> np.ndarray | None:
        idx = col_map.get(name)
        if idx is None or idx >= d:
            return None
        return np.nan_to_num(np.asarray(X[:, idx], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    bo1 = _col("ctx_is_bo1")
    if bo1 is not None:
        out[:, 0] = bo1

    z_a, z_b = _col("unc_map_zero_sample_a"), _col("unc_map_zero_sample_b")
    if z_a is not None and z_b is not None:
        out[:, 2] = 0.5 * (z_a + z_b)

    c_a, c_b = _col("unc_cold_start_a"), _col("unc_cold_start_b")
    if c_a is not None and c_b is not None:
        out[:, 3] = 0.5 * (c_a + c_b)

    h2h = _col("h2h_has_history")
    if h2h is not None:
        out[:, 4] = h2h

    po = _col("ctx_is_playoffs")
    if po is not None:
        out[:, 5] = po

    lan = _col("ctx_lan_flag")
    if lan is not None:
        out[:, 6] = lan

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class IdentityCalibrator:
    """No-op symmetric calibrator preserving already well-calibrated raw probabilities."""

    kind = "identity"

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> IdentityCalibrator:
        del p_raw, y, sample_weights, context
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        del context
        return _clip_probs(p_raw)


class SymmetricBetaCalibrator:
    """
    Symmetric Beta calibration (a = b > 0, c = 0):
        P_cal(p) = sigmoid(a * logit(p))
    Preserves exact mirror symmetry P(A) + P(B) == 1.
    """

    kind = "symmetric_beta"

    def __init__(self) -> None:
        self.a: float = 1.0

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> SymmetricBetaCalibrator:
        del context
        if len(p_raw) < 20 or len(np.unique(y)) < 2:
            self.a = 1.0
            return self
        p = _clip_probs(p_raw)
        logits = np.log(p / (1.0 - p))
        y_f = y.astype(np.float64)
        w = _normalize_weights(sample_weights, len(p))

        def loss(a: float) -> float:
            pred = _sigmoid(a * logits)
            bce = _weighted_bce(y_f, pred, w)
            reg = 8e-3 * (a - 1.0) ** 2
            return bce + reg

        res = minimize_scalar(loss, bounds=(0.25, 4.0), method="bounded")
        self.a = float(res.x)
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        del context
        p = _clip_probs(p_raw)
        logits = np.log(p / (1.0 - p))
        return _sigmoid(self.a * logits)


class SymmetricTailSplineCalibrator:
    """
    Strictly odd, strictly monotonic piecewise-linear spline in logit space:
        g(z) = sign(z) * (s0 * seg0(|z|) + s1 * seg1(|z|) + s2 * seg2(|z|) + s3 * seg3(|z|))
    with positive segment slopes s_k >= 0.05 (knots at |z| = 0.45, 0.90, 1.40).
    Guarantees P(A > B) + P(B > A) == 1.0 while correcting tail overconfidence.
    """

    kind = "symmetric_spline"
    KNOTS: tuple[float, float, float] = (0.45, 0.90, 1.40)

    def __init__(self, *, reg_smooth: float = 2e-3, reg_anchor: float = 1e-3) -> None:
        self.slopes: np.ndarray = np.ones(4, dtype=np.float64)
        self.reg_smooth = float(reg_smooth)
        self.reg_anchor = float(reg_anchor)

    @classmethod
    def _eval_spline_logits(cls, logits: np.ndarray, slopes: np.ndarray) -> np.ndarray:
        abs_z = np.abs(logits)
        c1, c2, c3 = cls.KNOTS
        b0 = np.minimum(abs_z, c1)
        b1 = np.clip(abs_z - c1, 0.0, c2 - c1)
        b2 = np.clip(abs_z - c2, 0.0, c3 - c2)
        b3 = np.maximum(0.0, abs_z - c3)
        mag = slopes[0] * b0 + slopes[1] * b1 + slopes[2] * b2 + slopes[3] * b3
        return np.sign(logits) * mag

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> SymmetricTailSplineCalibrator:
        del context
        if len(p_raw) < 40 or len(np.unique(y)) < 2:
            self.slopes = np.ones(4, dtype=np.float64)
            return self
        p = _clip_probs(p_raw)
        logits = np.log(p / (1.0 - p))
        y_f = np.asarray(y, dtype=np.float64)
        w = _normalize_weights(sample_weights, len(p))

        # Anchor initial slope to univariate SymmetricBeta
        base_beta = SymmetricBetaCalibrator().fit(p, y_f, sample_weights=w)
        x0 = np.full(4, float(np.clip(base_beta.a, 0.25, 2.5)), dtype=np.float64)

        def obj(slopes: np.ndarray) -> float:
            pred = _sigmoid(self._eval_spline_logits(logits, slopes))
            bce = _weighted_bce(y_f, pred, w)
            smooth = float(np.sum(np.diff(slopes) ** 2))
            anchor = float((slopes[0] - 1.0) ** 2 + 0.25 * np.sum((slopes[1:] - 1.0) ** 2))
            return bce + self.reg_smooth * smooth + self.reg_anchor * anchor

        res = minimize(
            obj,
            x0=x0,
            bounds=[(0.15, 3.0), (0.05, 3.0), (0.05, 3.0), (0.05, 3.0)],
            method="L-BFGS-B",
        )
        self.slopes = np.asarray(res.x, dtype=np.float64)
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        del context
        p = _clip_probs(p_raw)
        logits = np.log(p / (1.0 - p))
        return _sigmoid(self._eval_spline_logits(logits, self.slopes))


class ContextTemperatureCalibrator:
    """
    Mirror-invariant context-conditioned temperature & tail-damping calibrator:
        g(z, c) = exp(b0 + b_ctx^T c_std + b_tail * log(1 + |z|)) * z
    Since exp(...) > 0 and g(-z, c) == -g(z, c), symmetry P(A) + P(B) == 1
    and strict monotonicity in p_raw hold identically for every matchup context.
    """

    kind = "context_temp"

    def __init__(self, *, reg_ctx: float = 0.45, reg_tail: float = 0.12, reg_b0: float = 0.03) -> None:
        self.b0: float = 0.0
        self.b_tail: float = 0.0
        self.b_ctx: np.ndarray = np.zeros(0, dtype=np.float64)
        self.ctx_mean: np.ndarray = np.zeros(0, dtype=np.float64)
        self.ctx_scale: np.ndarray = np.ones(0, dtype=np.float64)
        self.reg_ctx = float(reg_ctx)
        self.reg_tail = float(reg_tail)
        self.reg_b0 = float(reg_b0)

    def _prepare_ctx(self, context: np.ndarray | None, n: int) -> np.ndarray:
        if context is None or context.ndim != 2 or len(context) != n or context.shape[1] == 0:
            return np.zeros((n, 0), dtype=np.float64)
        if len(self.ctx_mean) != context.shape[1]:
            return np.zeros((n, 0), dtype=np.float64)
        z = (np.asarray(context, dtype=np.float64) - self.ctx_mean) / self.ctx_scale
        return np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -3.0, 3.0)

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> ContextTemperatureCalibrator:
        n = len(p_raw)
        if n < 40 or len(np.unique(y)) < 2:
            self.b0, self.b_tail = 0.0, 0.0
            self.b_ctx = np.zeros(0, dtype=np.float64)
            return self
        p = _clip_probs(p_raw)
        logits = np.log(p / (1.0 - p))
        log_tail = np.log1p(np.abs(logits))
        y_f = np.asarray(y, dtype=np.float64)
        w = _normalize_weights(sample_weights, n)

        active_cols: list[int] = []
        if context is not None and context.ndim == 2 and len(context) == n and context.shape[1] > 0:
            ctx_raw = np.nan_to_num(np.asarray(context, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            # Only fit non-constant context columns so dead columns stay 0
            stds = np.std(ctx_raw, axis=0)
            active_cols = [j for j in range(ctx_raw.shape[1]) if stds[j] > 1e-4]
            self.ctx_mean = np.mean(ctx_raw, axis=0)
            self.ctx_scale = np.where(stds > 1e-4, stds, 1.0)
            ctx_std = self._prepare_ctx(ctx_raw, n)
        else:
            self.ctx_mean = np.zeros(0, dtype=np.float64)
            self.ctx_scale = np.ones(0, dtype=np.float64)
            ctx_std = np.zeros((n, 0), dtype=np.float64)

        k_active = len(active_cols)
        base_beta = SymmetricBetaCalibrator().fit(p, y_f, sample_weights=w)
        b0_init = float(np.log(max(0.25, min(3.0, base_beta.a))))
        x0 = np.zeros(2 + k_active, dtype=np.float64)
        x0[0] = b0_init

        ctx_act = ctx_std[:, active_cols] if k_active > 0 else np.zeros((n, 0), dtype=np.float64)

        def obj(params: np.ndarray) -> float:
            b0 = float(params[0])
            b_tail = float(params[1])
            b_act = params[2:]
            eta = b0 + b_tail * log_tail
            if k_active > 0:
                eta = eta + ctx_act @ b_act
            scale = np.exp(np.clip(eta, -2.5, 2.0))
            pred = _sigmoid(scale * logits)
            bce = _weighted_bce(y_f, pred, w)
            reg = self.reg_b0 * (b0 ** 2) + self.reg_tail * (b_tail ** 2)
            if k_active > 0:
                reg += self.reg_ctx * float(np.sum(b_act ** 2))
            return bce + reg

        bounds = [(-1.6, 1.5), (-0.8, 0.8)] + [(-0.35, 0.35)] * k_active
        res = minimize(obj, x0=x0, bounds=bounds, method="L-BFGS-B")
        self.b0 = float(res.x[0])
        self.b_tail = float(res.x[1])
        self.b_ctx = np.zeros(len(self.ctx_mean), dtype=np.float64)
        for idx_pos, orig_col in enumerate(active_cols):
            self.b_ctx[orig_col] = float(res.x[2 + idx_pos])
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        p = _clip_probs(p_raw)
        logits = np.log(p / (1.0 - p))
        eta = self.b0 + self.b_tail * np.log1p(np.abs(logits))
        ctx_std = self._prepare_ctx(context, len(p))
        if ctx_std.shape[1] == len(self.b_ctx) and len(self.b_ctx) > 0:
            eta = eta + ctx_std @ self.b_ctx
        scale = np.exp(np.clip(eta, -2.5, 2.0))
        return _sigmoid(scale * logits)


class BetaCalibrator:
    """Full 3-parameter Beta Calibration (Kull et al., AISTATS 2017)."""

    kind = "beta"

    def __init__(self) -> None:
        self.a: float = 1.0
        self.b: float = 1.0
        self.c: float = 0.0

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> BetaCalibrator:
        del context
        if len(p_raw) < 30 or len(np.unique(y)) < 2:
            self.a, self.b, self.c = 1.0, 1.0, 0.0
            return self
        p = _clip_probs(p_raw)
        y_f = y.astype(np.float64)
        w = _normalize_weights(sample_weights, len(p))
        p_aug = np.concatenate([p, 1.0 - p])
        y_aug = np.concatenate([y_f, 1.0 - y_f])
        w_aug = np.concatenate([w, w])
        ln_p = np.log(p_aug)
        ln_1mp = np.log(1.0 - p_aug)

        def loss(params: np.ndarray) -> float:
            a, b, c = params
            z = a * ln_p - b * ln_1mp + c
            pred = _sigmoid(z)
            bce = _weighted_bce(y_aug, pred, w_aug)
            reg = 1e-3 * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + c**2)
            return float(bce + reg)

        res = minimize(
            loss,
            x0=np.array([1.0, 1.0, 0.0]),
            bounds=[(0.15, 5.0), (0.15, 5.0), (-2.0, 2.0)],
            method="L-BFGS-B",
        )
        self.a, self.b, self.c = float(res.x[0]), float(res.x[1]), float(res.x[2])
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        del context
        p = _clip_probs(p_raw)
        z_ab = self.a * np.log(p) - self.b * np.log(1.0 - p) + self.c
        z_ba = self.a * np.log(1.0 - p) - self.b * np.log(p) + self.c
        return 0.5 * (_sigmoid(z_ab) + (1.0 - _sigmoid(z_ba)))


class PlattCalibrator:
    """2-parameter Platt Scaling on log-odds (mirror-symmetrized)."""

    kind = "platt"

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=10.0)
        self._fitted = False

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> PlattCalibrator:
        del context
        if len(p_raw) < 20 or len(np.unique(y)) < 2:
            self._fitted = False
            return self
        p = _clip_probs(p_raw)
        p_aug = np.concatenate([p, 1.0 - p])
        y_aug = np.concatenate([y.astype(int), 1 - y.astype(int)])
        w = _normalize_weights(sample_weights, len(p))
        w_aug = np.concatenate([w, w])
        logits = np.log(p_aug / (1.0 - p_aug)).reshape(-1, 1)
        self._lr.fit(logits, y_aug, sample_weight=w_aug)
        self._fitted = True
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        del context
        p = _clip_probs(p_raw)
        if not self._fitted:
            return p
        logits_ab = np.log(p / (1.0 - p)).reshape(-1, 1)
        logits_ba = -logits_ab
        p_ab = np.asarray(self._lr.predict_proba(logits_ab)[:, 1], dtype=np.float64)
        p_ba = np.asarray(self._lr.predict_proba(logits_ba)[:, 1], dtype=np.float64)
        return 0.5 * (p_ab + (1.0 - p_ba))


class IsotonicCalibrator:
    """Non-parametric Isotonic Regression calibrator (mirror-symmetrized; safe on large samples)."""

    kind = "isotonic"

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip")
        self._fitted = False

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> IsotonicCalibrator:
        del context
        if len(p_raw) < 50 or len(np.unique(y)) < 2:
            self._fitted = False
            return self
        p = _clip_probs(p_raw)
        p_aug = np.concatenate([p, 1.0 - p])
        y_aug = np.concatenate([y.astype(np.float64), 1.0 - y.astype(np.float64)])
        w = _normalize_weights(sample_weights, len(p))
        w_aug = np.concatenate([w, w])
        self._iso.fit(p_aug, y_aug, sample_weight=w_aug)
        self._fitted = True
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        del context
        p = _clip_probs(p_raw)
        if not self._fitted:
            return p
        p_ab = np.asarray(self._iso.transform(p), dtype=np.float64)
        p_ba = np.asarray(self._iso.transform(1.0 - p), dtype=np.float64)
        return 0.5 * (p_ab + (1.0 - p_ba))


class ShrunkIsotonicCalibrator:
    """
    Shrinkage blend between SymmetricBeta and mirror-symmetrized IsotonicRegression:
        P_cal(p) = (1 - lam) * P_sym_beta(p) + lam * P_isotonic(p)
    where lam in [0.0, 0.60] is chosen by internal chronological CV inside the
    calibration pool to eliminate step overfitting on tail bins.
    """

    kind = "shrunk_isotonic"

    def __init__(self) -> None:
        self._beta = SymmetricBetaCalibrator()
        self._iso = IsotonicCalibrator()
        self.lam: float = 0.25

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> ShrunkIsotonicCalibrator:
        del context
        n = len(p_raw)
        if n < 80 or len(np.unique(y)) < 2:
            self._beta.fit(p_raw, y, sample_weights=sample_weights)
            self.lam = 0.0
            return self

        p = _clip_probs(p_raw)
        y_f = np.asarray(y, dtype=np.float64)
        w = _normalize_weights(sample_weights, n)

        n_splits = 5 if n >= 250 else (4 if n >= 160 else 3)
        splits = np.array_split(np.arange(n), n_splits)
        oof_b = np.empty(n, dtype=np.float64)
        oof_i = np.empty(n, dtype=np.float64)
        covered = np.zeros(n, dtype=bool)
        for fold_idx in range(1, n_splits):
            va = splits[fold_idx]
            tr = np.concatenate(splits[:fold_idx])
            if len(tr) < 40 or len(np.unique(y_f[tr])) < 2 or len(va) == 0:
                continue
            fb = SymmetricBetaCalibrator().fit(p[tr], y_f[tr], sample_weights=w[tr])
            fi = IsotonicCalibrator().fit(p[tr], y_f[tr], sample_weights=w[tr])
            oof_b[va] = fb.transform(p[va])
            oof_i[va] = fi.transform(p[va])
            covered[va] = True

        best_lam = 0.0
        best_score = float("inf")
        if int(np.sum(covered)) >= 40:
            y_cov = y_f[covered]
            w_cov = w[covered]
            pb_cov = oof_b[covered]
            pi_cov = oof_i[covered]
            for lam in (0.0, 0.10, 0.20, 0.30, 0.40):
                p_mix = _clip_probs((1.0 - lam) * pb_cov + lam * pi_cov)
                ll = _weighted_bce(y_cov, p_mix, w_cov)
                brier = float(np.average((p_mix - y_cov) ** 2, weights=w_cov))
                ece = _quick_ece(y_cov, p_mix, w_cov)
                score = ll + 0.10 * brier + 0.25 * max(0.0, ece - 0.015) + 0.10 * ece
                if score < best_score:
                    best_score = score
                    best_lam = lam
        self.lam = float(best_lam)
        self._beta.fit(p, y_f, sample_weights=w)
        if self.lam > 0.0:
            self._iso.fit(p, y_f, sample_weights=w)
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        del context
        pb = self._beta.transform(p_raw)
        if self.lam <= 0.0 or not self._iso._fitted:
            return pb
        pi = self._iso.transform(p_raw)
        return np.clip((1.0 - self.lam) * pb + self.lam * pi, 1e-6, 1.0 - 1e-6)


def _quick_ece(y_true: np.ndarray, p_pred: np.ndarray, sample_weights: np.ndarray | None = None, n_bins: int = 10) -> float:
    n = len(y_true)
    if n < 10:
        return 0.0
    w = _normalize_weights(sample_weights, n)
    y_sym = np.concatenate([y_true, 1.0 - y_true])
    p_sym = np.concatenate([p_pred, 1.0 - p_pred])
    w_sym = np.concatenate([w, w])
    order = np.argsort(p_sym)
    ps, ys, ws = p_sym[order], y_sym[order], w_sym[order]
    splits = np.array_split(np.arange(len(y_sym)), min(n_bins, max(2, n // 20)))
    w_tot = max(1e-12, float(np.sum(ws)))
    return float(
        sum(
            (float(np.sum(ws[ix])) / w_tot)
            * abs(float(np.average(ps[ix], weights=ws[ix])) - float(np.average(ys[ix], weights=ws[ix])))
            for ix in splits
            if len(ix) > 0 and float(np.sum(ws[ix])) > 0.0
        )
    )


class AutoFineGrainedCalibrator:
    """
    Selects the best symmetric calibrator among ``symmetric_beta``, ``symmetric_spline``,
    ``context_temp``, and ``shrunk_isotonic`` via internal chronological CV inside the
    calibration pool (zero holdout contact), then refits the winning calibrator on the
    full calibration pool.
    """

    kind = "auto_fine"
    CANDIDATES: tuple[str, ...] = (
        "identity",
        "symmetric_beta",
        "symmetric_spline",
        "context_temp",
        "shrunk_isotonic",
    )

    def __init__(self) -> None:
        self.selected_kind: str = "symmetric_beta"
        self.calibrator: Any = SymmetricBetaCalibrator()
        self.diagnostics: dict[str, Any] = {}

    def fit(
        self,
        p_raw: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        context: np.ndarray | None = None,
    ) -> AutoFineGrainedCalibrator:
        n = len(p_raw)
        if n < 80 or len(np.unique(y)) < 2:
            self.selected_kind = "symmetric_beta"
            self.calibrator = SymmetricBetaCalibrator().fit(p_raw, y, sample_weights=sample_weights)
            self.diagnostics = {"selected_kind": "symmetric_beta", "n_cal": int(n), "cv_scores": {}}
            return self

        p = _clip_probs(p_raw)
        y_f = np.asarray(y, dtype=np.float64)
        w = _normalize_weights(sample_weights, n)
        has_ctx = context is not None and context.ndim == 2 and len(context) == n

        # Chronological forward expanding validation (each past prefix calibrates future block)
        n_splits = 5 if n >= 250 else (4 if n >= 160 else 3)
        splits = np.array_split(np.arange(n), n_splits)
        cv_scores: dict[str, dict[str, float]] = {}

        for cand in self.CANDIDATES:
            if cand == "context_temp" and not has_ctx:
                continue
            oof_p = np.empty(n, dtype=np.float64)
            covered = np.zeros(n, dtype=bool)
            for fold_idx in range(1, n_splits):
                va = splits[fold_idx]
                tr = np.concatenate(splits[:fold_idx])
                if len(tr) < 40 or len(np.unique(y_f[tr])) < 2 or len(va) == 0:
                    continue
                cal = create_calibrator(cand)
                cal.fit(
                    p[tr],
                    y_f[tr],
                    sample_weights=w[tr],
                    context=context[tr] if has_ctx and context is not None else None,
                )
                oof_p[va] = cal.transform(
                    p[va],
                    context=context[va] if has_ctx and context is not None else None,
                )
                covered[va] = True

            if int(np.sum(covered)) < 35:
                continue
            yc, pc, wc = y_f[covered], _clip_probs(oof_p[covered]), w[covered]
            ll = _weighted_bce(yc, pc, wc)
            brier = float(np.average((pc - yc) ** 2, weights=wc))
            ece = _quick_ece(yc, pc, wc)
            dof_pen = {
                "identity": 0.0,
                "symmetric_beta": 0.00020,
                "symmetric_spline": 0.00035,
                "shrunk_isotonic": 0.00040,
                "context_temp": 0.00045,
            }.get(cand, 0.00030)
            cv_scores[cand] = {
                "cv_log_loss": round(ll, 6),
                "cv_brier": round(brier, 6),
                "cv_ece": round(ece, 5),
                # Strongly penalize excess OOF calibration error and unneeded degrees of freedom
                "selection_score": round(ll + dof_pen + 0.45 * max(0.0, ece - 0.015) + 0.15 * ece, 6),
            }

        best_kind = "symmetric_beta"
        if cv_scores:
            best_kind = min(
                cv_scores.keys(),
                key=lambda k: (cv_scores[k]["selection_score"], cv_scores[k]["cv_log_loss"]),
            )

        self.selected_kind = best_kind
        self.calibrator = create_calibrator(best_kind)
        self.calibrator.fit(p, y_f, sample_weights=w, context=context if has_ctx else None)
        self.diagnostics = {
            "selected_kind": best_kind,
            "n_cal": int(n),
            "cv_scores": cv_scores,
        }
        return self

    def transform(
        self,
        p_raw: np.ndarray,
        *,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.calibrator.transform(p_raw, context=context)


def create_calibrator(kind: str = "symmetric_beta") -> Calibrator:
    norm = kind.strip().lower()
    if norm in ("identity", "none", "raw"):
        return IdentityCalibrator()
    if norm in ("symmetric_beta", "sym_beta", "temperature", "temp"):
        return SymmetricBetaCalibrator()
    if norm in ("symmetric_spline", "sym_spline", "spline"):
        return SymmetricTailSplineCalibrator()
    if norm in ("context_temp", "context_temperature", "hetero_temp"):
        return ContextTemperatureCalibrator()
    if norm in ("shrunk_isotonic", "blend_isotonic"):
        return ShrunkIsotonicCalibrator()
    if norm in ("auto_fine", "auto_calibrated", "fine"):
        return AutoFineGrainedCalibrator()
    if norm == "beta":
        return BetaCalibrator()
    if norm == "platt":
        return PlattCalibrator()
    if norm == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"Unsupported calibrator kind: {kind}")
