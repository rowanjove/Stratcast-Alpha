"""PyTorch CUDA deep tabular architectures: `M10_TabM` (`tabm` + `rtdl_num_embeddings`) & `M11_RealMLP`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import rtdl_num_embeddings
import tabm
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from stratcast.backtest.splitting import EvaluationSplitter
from stratcast.compute.device_manager import ComputeCancelToken, DeviceManager
from stratcast.core.clock import format_utc, utc_now
from stratcast.models._symmetry import augment_mirrored_fit, impute_with_medians, mirror_input
from stratcast.models.base import ModelArtifact, PredictionResult, build_default_calibrator
from stratcast.models.calibration import create_calibrator


class _ResidualMLPNet(nn.Module):
    """RealMLP-inspired residual tabular architecture with numerical embeddings & SiLU gating."""

    def __init__(self, n_features: int, d_embedding: int = 8, d_hidden: int = 160, n_blocks: int = 3, dropout: float = 0.22) -> None:
        super().__init__()
        self.emb = rtdl_num_embeddings.LinearReLUEmbeddings(n_features, d_embedding=d_embedding)
        in_dim = n_features * d_embedding
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU())
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_hidden),
                    nn.Linear(d_hidden, d_hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_hidden, d_hidden),
                    nn.Dropout(dropout),
                )
                for _ in range(n_blocks)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(d_hidden), nn.Linear(d_hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.emb(x).flatten(1)
        h = self.in_proj(z)
        for blk in self.blocks:
            h = h + blk(h)
        out: torch.Tensor = self.head(h).squeeze(-1)
        return out


class _TorchTabularBase:
    """Shared strict-PIT GPU training loop (cosine LR, early stopping, cancel/pause, CPU state checkpoints)."""

    model_id = "BaseNeural"

    def __init__(
        self,
        calibrator_kind: str = "symmetric_beta",
        *,
        device: str = "auto",
        backend: str = "tabm_cuda",
        d_embedding: int = 8,
        d_block: int = 128,
        n_blocks: int = 2,
        k_heads: int = 16,
        dropout: float = 0.25,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 32,
        patience: int = 7,
        seed: int = 42,
        cancel_token: ComputeCancelToken | None = None,
    ) -> None:
        self.calibrator_kind = calibrator_kind
        self.device_requested = device
        self.backend: Any = backend
        self.d_embedding = d_embedding
        self.d_block = d_block
        self.n_blocks = n_blocks
        self.k_heads = k_heads
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.cancel_token = cancel_token

        self.medians: np.ndarray | None = None
        self.scaler = StandardScaler()
        self.in_dim: int = 0
        self.cpu_state_dict: dict[str, torch.Tensor] | None = None
        self.calibrator = build_default_calibrator()
        self.device_actual = "cpu"
        self.fallback_reason: str | None = None
        self.history: dict[str, Any] = {}
        self._infer_cache: tuple[str, nn.Module] | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_infer_cache"] = None
        state["cancel_token"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._infer_cache = None

    def _build_net(self, in_dim: int) -> nn.Module:
        raise NotImplementedError

    def _forward_logits_and_std(self, net: nn.Module, x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _aug_x(self, X: np.ndarray, tau: np.ndarray) -> np.ndarray:
        return np.column_stack([X, tau]).astype(np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tau_train: np.ndarray,
        sample_weights: np.ndarray | None = None,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
        tau_cal: np.ndarray | None = None,
        *,
        train_meta: Sequence[Mapping[str, Any]] | None = None,
    ) -> ModelArtifact:
        self._infer_cache = None
        res = DeviceManager.resolve(self.device_requested, backend=self.backend)
        self.device_actual = res.resolved_device
        self.fallback_reason = res.fallback_reason
        torch_dev = torch.device(res.resolved_device)

        torch.manual_seed(self.seed)
        if res.use_gpu:
            torch.cuda.manual_seed_all(self.seed)

        n = len(y_train)
        if n < 60 or len(np.unique(y_train)) < 2:
            self.cpu_state_dict = None
            return ModelArtifact(
                model_id=self.model_id,
                model_version="2.0.0",
                calibrator_kind=self.calibrator.kind,
                trained_at_utc=format_utc(utc_now()),
                cutoff_utc=format_utc(utc_now()),
                train_samples=n,
                cal_samples=0,
                model_obj=self,
            )

        # Chronological series-grouped + 24h-purged internal validation split inside X_train (never X_cal/test!)
        tr_idx: np.ndarray | None = None
        va_idx: np.ndarray | None = None
        if train_meta is not None and len(train_meta) == n:
            n_tourneys = len({str(m.get("tournament_id", "")) for m in train_meta if m.get("tournament_id")})
            g_lvl = "tournament" if n_tourneys >= 6 else "series"
            sp = EvaluationSplitter(
                group_level=g_lvl, purge_hours=24, min_train_rows=30, min_calibration_rows=20
            ).split_train_calibration(train_meta, calibration_fraction=0.15)
            if not sp.degraded and sp.train_idx and sp.calibration_idx and len(np.unique(y_train[list(sp.calibration_idx)])) >= 2:
                tr_idx = np.asarray(sp.train_idx, dtype=np.intp)
                va_idx = np.asarray(sp.calibration_idx, dtype=np.intp)
        if tr_idx is not None and va_idx is not None:
            has_val = True
            X_tr_raw, y_tr_raw, tau_tr_raw = X_train[tr_idx], y_train[tr_idx], tau_train[tr_idx]
            w_tr_raw = sample_weights[tr_idx] if sample_weights is not None else None
            X_va_raw, y_va_raw, tau_va_raw = X_train[va_idx], y_train[va_idx], tau_train[va_idx]
        else:
            val_cut = int(n * 0.85)
            has_val = (n - val_cut) >= 30 and len(np.unique(y_train[val_cut:])) >= 2
            X_tr_raw = X_train[:val_cut] if has_val else X_train
            y_tr_raw = y_train[:val_cut] if has_val else y_train
            tau_tr_raw = tau_train[:val_cut] if has_val else tau_train
            w_tr_raw = sample_weights[:val_cut] if (sample_weights is not None and has_val) else sample_weights
            X_va_raw, y_va_raw, tau_va_raw = X_train[val_cut:], y_train[val_cut:], tau_train[val_cut:]

        X_tr_aug, y_tr_aug, tau_tr_aug, w_tr_aug = augment_mirrored_fit(X_tr_raw, y_tr_raw, tau_tr_raw, w_tr_raw)
        if w_tr_aug is not None:
            w_tr_aug = 0.5 * w_tr_aug
        X_tr_imp, self.medians = impute_with_medians(X_tr_aug)
        X_tr_feat = self._aug_x(X_tr_imp, tau_tr_aug)
        self.in_dim = int(X_tr_feat.shape[1])
        X_tr_s = self.scaler.fit_transform(X_tr_feat).astype(np.float32)

        if has_val:
            Xv_aug, yv_aug, tauv_aug, _ = augment_mirrored_fit(X_va_raw, y_va_raw, tau_va_raw)
            Xv_imp, _ = impute_with_medians(Xv_aug, self.medians)
            Xv_s = self.scaler.transform(self._aug_x(Xv_imp, tauv_aug)).astype(np.float32)
            xv_t = torch.tensor(Xv_s, dtype=torch.float32, device=torch_dev)
            yv_t = torch.tensor(yv_aug, dtype=torch.float32, device=torch_dev)

        x_t = torch.tensor(X_tr_s, dtype=torch.float32, device=torch_dev)
        y_t = torch.tensor(y_tr_aug, dtype=torch.float32, device=torch_dev)
        w_t = (
            torch.tensor(w_tr_aug, dtype=torch.float32, device=torch_dev)
            if w_tr_aug is not None
            else torch.ones(len(y_tr_aug), dtype=torch.float32, device=torch_dev)
        )

        net = self._build_net(self.in_dim).to(torch_dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)  # type: ignore[attr-defined]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.max_epochs))
        bce = nn.BCEWithLogitsLoss(reduction="none")

        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        train_curve: list[float] = []
        val_curve: list[float] = []
        bs = min(self.batch_size, res.recommended_nn_batch, max(32, len(y_tr_aug) // 4))

        rng = np.random.default_rng(self.seed)
        for epoch in range(1, self.max_epochs + 1):
            if self.cancel_token is not None:
                self.cancel_token.check()
            net.train()
            perm = torch.tensor(rng.permutation(len(y_tr_aug)), dtype=torch.long, device=torch_dev)
            ep_loss = 0.0
            ep_cnt = 0
            for st in range(0, len(y_tr_aug), bs):
                idx = perm[st : st + bs]
                xb, yb, wb = x_t[idx], y_t[idx], w_t[idx]
                opt.zero_grad()
                loss = self._compute_train_loss(net, xb, yb, wb, bce)
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item()) * len(idx)
                ep_cnt += len(idx)
            sched.step()
            tr_l = ep_loss / max(1, ep_cnt)
            train_curve.append(round(tr_l, 5))

            if has_val:
                net.eval()
                with torch.no_grad():
                    v_logits, _ = self._forward_logits_and_std(net, xv_t)
                    v_loss = float(bce(v_logits, yv_t).mean().item())
                val_curve.append(round(v_loss, 5))
                if v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    best_epoch = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_epoch = epoch

        if res.use_gpu:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        self.cpu_state_dict = best_state
        self.history = {
            "epochs_run": len(train_curve),
            "best_epoch": best_epoch,
            "best_val_loss": None if best_loss == float("inf") else round(best_loss, 5),
            "train_curve": train_curve[-10:],
            "val_curve": val_curve[-10:],
            "device_actual": self.device_actual,
        }

        self.calibrator = create_calibrator(self.calibrator_kind)
        if self.cpu_state_dict is not None and X_cal is not None and y_cal is not None and len(y_cal) >= 20:
            tau_c = tau_cal if tau_cal is not None else np.ones(len(y_cal), dtype=np.float32)
            p_c, _ = self._predict_raw_and_std(X_cal, tau_c)
            self.calibrator.fit(p_c, y_cal)

        return ModelArtifact(
            model_id=self.model_id,
            model_version="2.0.0",
            calibrator_kind=self.calibrator.kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=n,
            cal_samples=int(len(y_cal)) if y_cal is not None else 0,
            model_obj=self,
            metadata={
                "device_actual": self.device_actual,
                "fallback_reason": self.fallback_reason,
                **self.history,
            },
        )

    def _compute_train_loss(
        self,
        net: nn.Module,
        xb: torch.Tensor,
        yb: torch.Tensor,
        wb: torch.Tensor,
        bce: nn.Module,
    ) -> torch.Tensor:
        logits, _ = self._forward_logits_and_std(net, xb)
        res_t: torch.Tensor = (bce(logits, yb) * wb).mean()
        return res_t

    def _predict_raw_and_std(self, X: np.ndarray, tau_ab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.cpu_state_dict is None or X.shape[0] == 0:
            return np.full(X.shape[0], 0.5, dtype=np.float64), np.full(X.shape[0], 0.08, dtype=np.float64)

        req_dev = getattr(self, "_infer_device", None) or "auto"
        res = DeviceManager.resolve(req_dev, backend=self.backend)
        torch_dev = torch.device(res.resolved_device)
        cache = getattr(self, "_infer_cache", None)
        if cache is not None and cache[0] == res.resolved_device:
            net = cache[1]
        else:
            net = self._build_net(self.in_dim).to(torch_dev)
            net.load_state_dict({k: v.to(torch_dev) for k, v in self.cpu_state_dict.items()})
            net.eval()
            self._infer_cache = (res.resolved_device, net)

        X_ab_imp, _ = impute_with_medians(X, self.medians)
        X_ba_imp, _ = impute_with_medians(mirror_input(X), self.medians)
        X_ab_s = self.scaler.transform(self._aug_x(X_ab_imp, tau_ab)).astype(np.float32)
        X_ba_s = self.scaler.transform(self._aug_x(X_ba_imp, tau_ab)).astype(np.float32)

        with torch.no_grad():
            n_rows = X_ab_s.shape[0]
            if n_rows <= 4096:
                t_both = torch.tensor(np.vstack([X_ab_s, X_ba_s]), dtype=torch.float32, device=torch_dev)
                l_both, s_both = self._forward_logits_and_std(net, t_both)
                l_ab, l_ba = l_both[:n_rows], l_both[n_rows:]
                s_ab, s_ba = s_both[:n_rows], s_both[n_rows:]
            else:
                t_ab = torch.tensor(X_ab_s, dtype=torch.float32, device=torch_dev)
                t_ba = torch.tensor(X_ba_s, dtype=torch.float32, device=torch_dev)
                l_ab, s_ab = self._forward_logits_and_std(net, t_ab)
                l_ba, s_ba = self._forward_logits_and_std(net, t_ba)
            p_ab64 = torch.sigmoid(l_ab).detach().cpu().numpy().astype(np.float64)
            p_ba64 = torch.sigmoid(l_ba).detach().cpu().numpy().astype(np.float64)
            ep64 = 0.5 * (
                s_ab.detach().cpu().numpy().astype(np.float64)
                + s_ba.detach().cpu().numpy().astype(np.float64)
            )
        p_out = np.clip(0.5 * (p_ab64 + (1.0 - p_ba64)), 1e-6, 1.0 - 1e-6)
        ep_out = np.clip(
            np.maximum(ep64, 0.02 + 0.14 * (1.0 - np.asarray(tau_ab, dtype=np.float64))),
            0.015,
            0.35,
        )
        return p_out, ep_out

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw, std_ep = self._predict_raw_and_std(X, tau_ab)
        p_cal = np.clip(self.calibrator.transform(p_raw), 1e-6, 1.0 - 1e-6)
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep)


class M10TabMModel(_TorchTabularBase):
    """`M10_TabM`: batch-ensemble TabM (`k=16` heads) + `LinearReLUEmbeddings` running on GTX 1060 CUDA."""

    model_id = "M10_TabM"

    def __init__(self, calibrator_kind: str = "symmetric_beta", **kwargs: Any) -> None:
        kwargs.setdefault("backend", "tabm_cuda")
        kwargs.setdefault("d_block", 96)
        kwargs.setdefault("n_blocks", 2)
        kwargs.setdefault("k_heads", 16)
        kwargs.setdefault("dropout", 0.25)
        super().__init__(calibrator_kind=calibrator_kind, **kwargs)

    def _build_net(self, in_dim: int) -> nn.Module:
        emb = rtdl_num_embeddings.LinearReLUEmbeddings(in_dim, d_embedding=self.d_embedding)
        net: nn.Module = tabm.TabM.make(
            n_num_features=in_dim,
            num_embeddings=emb,
            d_out=1,
            k=self.k_heads,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            dropout=self.dropout,
        )
        return net

    def _compute_train_loss(
        self,
        net: nn.Module,
        xb: torch.Tensor,
        yb: torch.Tensor,
        wb: torch.Tensor,
        bce: nn.Module,
    ) -> torch.Tensor:
        out = net(xb).squeeze(-1)  # (B, k)
        y_exp = yb.unsqueeze(1).expand_as(out)
        w_exp = wb.unsqueeze(1).expand_as(out)
        res_t: torch.Tensor = (bce(out, y_exp) * w_exp).mean()
        return res_t

    def _forward_logits_and_std(self, net: nn.Module, x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = net(x_t).squeeze(-1)  # (B, k)
        probs_k = torch.sigmoid(out)
        mean_p = torch.clamp(probs_k.mean(dim=1), 1e-6, 1.0 - 1e-6)
        mean_logit = torch.log(mean_p / (1.0 - mean_p))
        head_std = probs_k.std(dim=1)
        return mean_logit, head_std


class M11RealMLPModel(_TorchTabularBase):
    """`M11_RealMLP`: residual LayerNorm+SiLU MLP with numerical embeddings on GTX 1060 CUDA."""

    model_id = "M11_RealMLP"

    def __init__(self, calibrator_kind: str = "symmetric_beta", **kwargs: Any) -> None:
        kwargs.setdefault("backend", "torch_cuda")
        kwargs.setdefault("d_block", 160)
        kwargs.setdefault("n_blocks", 3)
        kwargs.setdefault("dropout", 0.22)
        super().__init__(calibrator_kind=calibrator_kind, **kwargs)

    def _build_net(self, in_dim: int) -> nn.Module:
        return _ResidualMLPNet(
            in_dim,
            d_embedding=self.d_embedding,
            d_hidden=self.d_block,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
        )

    def _forward_logits_and_std(self, net: nn.Module, x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = net(x_t)
        return logits, torch.full_like(logits, 0.035)
