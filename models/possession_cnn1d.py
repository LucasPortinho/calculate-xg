"""
Arquitetura Conv1D Multi-Escala em PyTorch para estimar o Valor de uma Posse de Bola
(sequência evento a evento, T = 10) com suporte aos 3 targets:
  1. Probabilidade da posse terminar em chute (will_shoot)
  2. Probabilidade da posse terminar em gol (will_score)
  3. Regressão do xG gerado pela posse (possession_xg)
Inclui inspeção dos filtros convolucionais 1D (kernels k = 2, 3, 4) e avaliação passo a passo.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


class CausalConv1dBranch(nn.Module):
    """
    Ramo convolucional 1D causal com kernel_size = k.
    Aplica left-padding de (k - 1) zeros para preservar o comprimento T e alinhar
    a ativação no instante t exatamente à combinação dos k eventos [t-k+1 ... t].
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward_raw_activation(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x, (self.kernel_size - 1, 0))
        return self.act(self.bn(self.conv(x_pad)))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.forward_raw_activation(x)
        return h * mask.unsqueeze(1)


class PossessionValueCNN1D(nn.Module):
    """
    Rede Neural Convolucional 1D para avaliação de posses de bola (sequências T = 10).

    - Extrai motivos táticos curtos de 2, 3 e 4 eventos consecutivos em paralelo
      (ex: Recuperação no meio + Passe vertical rápido + Condução entrando na área).
    - Refina temporalmente as representações com bloco Conv1D residual.
    - Combina Global Max Pooling (pico de perigo gerado na sequência),
      Global Mean Pooling (contexto médio da posse) e o Último Passo (estado imediatamente
      anterior ao desfecho da posse).
    """

    def __init__(
        self,
        in_channels: int = 13,
        branch_channels: int = 32,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.branch_channels = branch_channels

        self.branch_k2 = CausalConv1dBranch(in_channels, branch_channels, kernel_size=2)
        self.branch_k3 = CausalConv1dBranch(in_channels, branch_channels, kernel_size=3)
        self.branch_k4 = CausalConv1dBranch(in_channels, branch_channels, kernel_size=4)

        merged_channels = branch_channels * 3
        self.spatial_dropout = nn.Dropout1d(dropout * 0.6)

        self.temporal_conv = nn.Conv1d(merged_channels, merged_channels, kernel_size=3, padding=0)
        self.temporal_bn = nn.BatchNorm1d(merged_channels)
        self.temporal_act = nn.GELU()

        agg_dim = merged_channels * 3
        self.trunk = nn.Sequential(
            nn.Linear(agg_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )

        feat_dim = hidden_dim // 2
        self.head_shot = nn.Linear(feat_dim, 1)
        self.head_goal = nn.Linear(feat_dim, 1)
        self.head_xg_linear = nn.Linear(feat_dim, 1)

        self._init_heads()

    def _init_heads(self) -> None:
        nn.init.constant_(self.head_shot.bias, -2.0)
        nn.init.constant_(self.head_goal.bias, -4.2)
        nn.init.constant_(self.head_xg_linear.bias, -4.0)

    def extract_branch_activations(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> Dict[int, torch.Tensor]:
        """Retorna ativações (B, F, T) de cada escala de filtro 1D (k=2, 3, 4)."""
        return {
            2: self.branch_k2(x, mask),
            3: self.branch_k3(x, mask),
            4: self.branch_k4(x, mask),
        }

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        if mask is None:
            mask = torch.ones((x.shape[0], x.shape[2]), dtype=x.dtype, device=x.device)

        h2 = self.branch_k2(x, mask)
        h3 = self.branch_k3(x, mask)
        h4 = self.branch_k4(x, mask)

        h = torch.cat([h2, h3, h4], dim=1)
        h = self.spatial_dropout(h)

        h_pad = F.pad(h, (2, 0))
        h_res = self.temporal_act(self.temporal_bn(self.temporal_conv(h_pad)))
        h = (h + h_res) * mask.unsqueeze(1)

        neg_inf = torch.full_like(h, -1e9)
        h_for_max = torch.where(mask.unsqueeze(1) > 0.5, h, neg_inf)
        max_pool = h_for_max.max(dim=-1).values

        lengths = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_pool = h.sum(dim=-1) / lengths

        last_step = h[:, :, -1]

        pooled = torch.cat([max_pool, mean_pool, last_step], dim=-1)
        z = self.trunk(pooled)

        logit_shot = self.head_shot(z).squeeze(-1)
        logit_goal = self.head_goal(z).squeeze(-1)
        pred_xg = torch.sigmoid(self.head_xg_linear(z)).squeeze(-1)

        return {
            "logit_shot": logit_shot,
            "logit_goal": logit_goal,
            "prob_shot": torch.sigmoid(logit_shot),
            "prob_goal": torch.sigmoid(logit_goal),
            "pred_xg": pred_xg,
        }


class PossessionMultiTaskLoss(nn.Module):
    """
    Função de perda configurável:
      - 'multitask': otimiza simultaneamente chute (BCE), gol (BCE) e xG da posse (MSE ponderado)
      - 'shot': apenas classificação de chute
      - 'goal': apenas classificação de gol
      - 'xg': apenas regressão do xG da posse
    """

    def __init__(
        self,
        mode: str = "multitask",
        w_shot: float = 1.0,
        w_goal: float = 1.0,
        w_xg: float = 20.0,
    ):
        super().__init__()
        if mode not in {"multitask", "shot", "goal", "xg"}:
            raise ValueError(f"Modo inválido: {mode}")
        self.mode = mode
        self.w_shot = w_shot
        self.w_goal = w_goal
        self.w_xg = w_xg
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()

    def forward(
        self, outputs: Dict[str, torch.Tensor], targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        y_shot = targets[:, 0]
        y_goal = targets[:, 1]
        y_xg = targets[:, 2]

        loss_shot = self.bce(outputs["logit_shot"], y_shot)
        loss_goal = self.bce(outputs["logit_goal"], y_goal)
        loss_xg = self.mse(outputs["pred_xg"], y_xg)

        if self.mode == "shot":
            total = loss_shot
        elif self.mode == "goal":
            total = loss_goal
        elif self.mode == "xg":
            total = self.w_xg * loss_xg
        else:
            total = self.w_shot * loss_shot + self.w_goal * loss_goal + self.w_xg * loss_xg

        parts = {
            "total": float(total.detach().cpu()),
            "shot_bce": float(loss_shot.detach().cpu()),
            "goal_bce": float(loss_goal.detach().cpu()),
            "xg_mse": float(loss_xg.detach().cpu()),
        }
        return total, parts


def train_possession_model(
    model: PossessionValueCNN1D,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 25,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    mode: str = "multitask",
    patience: int = 7,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[PossessionValueCNN1D, pd.DataFrame]:
    """Treina a Conv1D com AdamW, agendamento cosseno e early stopping na perda de validação."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    criterion = PossessionMultiTaskLoss(mode=mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history_rows: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_sums = {"total": 0.0, "shot_bce": 0.0, "goal_bce": 0.0, "xg_mse": 0.0}
        tr_n = 0

        for bx, bmask, by in train_loader:
            bx = bx.to(device)
            bmask = bmask.to(device)
            by = by.to(device)

            optimizer.zero_grad()
            out = model(bx, bmask)
            loss, parts = criterion(out, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = bx.size(0)
            tr_n += bs
            for k in tr_sums:
                tr_sums[k] += parts[k] * bs

        scheduler.step()

        model.eval()
        va_sums = {"total": 0.0, "shot_bce": 0.0, "goal_bce": 0.0, "xg_mse": 0.0}
        va_n = 0
        with torch.no_grad():
            for bx, bmask, by in val_loader:
                bx = bx.to(device)
                bmask = bmask.to(device)
                by = by.to(device)
                out = model(bx, bmask)
                _, parts = criterion(out, by)
                bs = bx.size(0)
                va_n += bs
                for k in va_sums:
                    va_sums[k] += parts[k] * bs

        row = {
            "epoch": epoch,
            "train_loss": tr_sums["total"] / tr_n,
            "val_loss": va_sums["total"] / va_n,
            "train_shot_bce": tr_sums["shot_bce"] / tr_n,
            "val_shot_bce": va_sums["shot_bce"] / va_n,
            "train_goal_bce": tr_sums["goal_bce"] / tr_n,
            "val_goal_bce": va_sums["goal_bce"] / va_n,
            "train_xg_mse": tr_sums["xg_mse"] / tr_n,
            "val_xg_mse": va_sums["xg_mse"] / va_n,
        }
        history_rows.append(row)

        if row["val_loss"] < best_val_loss - 1e-5:
            best_val_loss = row["val_loss"]
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or epochs_no_improve == patience):
            print(
                f"Época {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {row['train_loss']:.4f} | Val Loss: {row['val_loss']:.4f} | "
                f"Val Shot BCE: {row['val_shot_bce']:.4f} | Val Goal BCE: {row['val_goal_bce']:.4f} | "
                f"Val xG RMSE: {np.sqrt(row['val_xg_mse']):.4f}"
            )

        if epochs_no_improve >= patience:
            if verbose:
                print(f"Early stopping acionado na época {epoch} (melhor Val Loss = {best_val_loss:.4f}).")
            break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history_rows)


@torch.no_grad()
def predict_possessions(
    model: PossessionValueCNN1D,
    loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """Executa inferência em lote retornando probabilidades e xG previsto."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    p_shot, p_goal, p_xg = [], [], []
    y_true = []

    for bx, bmask, by in loader:
        out = model(bx.to(device), bmask.to(device))
        p_shot.append(out["prob_shot"].cpu().numpy())
        p_goal.append(out["prob_goal"].cpu().numpy())
        p_xg.append(out["pred_xg"].cpu().numpy())
        y_true.append(by.numpy())

    y_all = np.concatenate(y_true, axis=0)
    return {
        "prob_shot": np.concatenate(p_shot, axis=0),
        "prob_goal": np.concatenate(p_goal, axis=0),
        "pred_xg": np.concatenate(p_xg, axis=0),
        "y_shot": y_all[:, 0],
        "y_goal": y_all[:, 1],
        "y_xg": y_all[:, 2],
    }


def evaluate_possession_predictions(preds: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Calcula métricas completas para os 3 targets da posse de bola."""
    y_shot, p_shot = preds["y_shot"], np.clip(preds["prob_shot"], 1e-7, 1 - 1e-7)
    y_goal, p_goal = preds["y_goal"], np.clip(preds["prob_goal"], 1e-7, 1 - 1e-7)
    y_xg, p_xg = preds["y_xg"], preds["pred_xg"]

    spearman_corr, _ = spearmanr(y_xg, p_xg)

    return {
        "shot_roc_auc": float(roc_auc_score(y_shot, p_shot)),
        "shot_pr_auc": float(average_precision_score(y_shot, p_shot)),
        "shot_log_loss": float(log_loss(y_shot, p_shot)),
        "shot_brier": float(brier_score_loss(y_shot, p_shot)),
        "shot_base_rate": float(np.mean(y_shot)),
        "shot_pred_mean": float(np.mean(p_shot)),
        "goal_roc_auc": float(roc_auc_score(y_goal, p_goal)),
        "goal_pr_auc": float(average_precision_score(y_goal, p_goal)),
        "goal_log_loss": float(log_loss(y_goal, p_goal)),
        "goal_brier": float(brier_score_loss(y_goal, p_goal)),
        "goal_base_rate": float(np.mean(y_goal)),
        "goal_pred_mean": float(np.mean(p_goal)),
        "xg_mae": float(mean_absolute_error(y_xg, p_xg)),
        "xg_rmse": float(np.sqrt(mean_squared_error(y_xg, p_xg))),
        "xg_r2": float(r2_score(y_xg, p_xg)),
        "xg_spearman": float(spearman_corr),
        "xg_real_sum": float(np.sum(y_xg)),
        "xg_pred_sum": float(np.sum(p_xg)),
    }


@torch.no_grad()
def predict_step_by_step_possession_value(
    model: PossessionValueCNN1D,
    scaler,
    X_raw_single: np.ndarray,
    mask_single: np.ndarray,
    raw_events_single: List[Dict],
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    Avalia a evolução evento a evento do valor da posse (P(Chute), P(Gol), xG da Posse).
    Constrói prefixos progressivos de 1, 2, ..., L eventos alinhados à direita em T.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    C, T = X_raw_single.shape
    valid_cols = np.where(mask_single > 0.5)[0]
    L = len(valid_cols)

    prefix_X = np.zeros((L, C, T), dtype=np.float32)
    prefix_mask = np.zeros((L, T), dtype=np.float32)

    valid_events_matrix = X_raw_single[:, valid_cols]
    for k in range(1, L + 1):
        prefix_X[k - 1, :, T - k :] = valid_events_matrix[:, :k]
        prefix_mask[k - 1, T - k :] = 1.0

    prefix_X_norm = scaler.transform(prefix_X, prefix_mask)
    tx = torch.as_tensor(prefix_X_norm, dtype=torch.float32, device=device)
    tm = torch.as_tensor(prefix_mask, dtype=torch.float32, device=device)
    out = model(tx, tm)

    prob_shot = out["prob_shot"].cpu().numpy()
    prob_goal = out["prob_goal"].cpu().numpy()
    pred_xg = out["pred_xg"].cpu().numpy()

    rows = []
    for k in range(L):
        ev = raw_events_single[k]
        rows.append(
            {
                "event_num": k + 1,
                "label_pt": ev["label_pt"],
                "player": ev["player"],
                "x": ev["x"],
                "y": ev["y"],
                "end_x": ev["end_x"],
                "end_y": ev["end_y"],
                "delta_t": ev["delta_t"],
                "under_pressure": ev["under_pressure"],
                "prob_shot": float(prob_shot[k]),
                "prob_goal": float(prob_goal[k]),
                "pred_xg": float(pred_xg[k]),
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def analyze_learned_1d_filters(
    model: PossessionValueCNN1D,
    X_norm: np.ndarray,
    mask: np.ndarray,
    meta_df: pd.DataFrame,
    raw_sequences: List[List[Dict]],
    top_sequences_per_scale: int = 5,
    device: Optional[torch.device] = None,
) -> Dict[int, Dict]:
    """
    Inspeciona o que os filtros 1D (kernels k = 2, 3, 4) aprenderam:
      1. Identifica, em cada escala k, o filtro cuja ativação máxima na posse tem maior
         correlação com o xG previsto (filtro detector de combinações perigosas).
      2. Extrai os pesos do filtro (C=13, k) e as sub-sequências reais de k eventos
         no conjunto de teste que mais ativaram esse filtro.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    N, C, T = X_norm.shape
    batch_size = 512

    acts_by_k = {2: [], 3: [], 4: []}
    pred_xg_list = []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        bx = torch.as_tensor(X_norm[start:end], dtype=torch.float32, device=device)
        bm = torch.as_tensor(mask[start:end], dtype=torch.float32, device=device)
        branch_acts = model.extract_branch_activations(bx, bm)
        out = model(bx, bm)
        pred_xg_list.append(out["pred_xg"].cpu().numpy())
        for k in (2, 3, 4):
            acts_by_k[k].append(branch_acts[k].cpu().numpy())

    pred_xg_all = np.concatenate(pred_xg_list, axis=0)
    branch_modules = {2: model.branch_k2, 3: model.branch_k3, 4: model.branch_k4}
    results: Dict[int, Dict] = {}

    for k in (2, 3, 4):
        act_k = np.concatenate(acts_by_k[k], axis=0)

        full_win_mask = np.zeros((N, T), dtype=bool)
        for t in range(k - 1, T):
            full_win_mask[:, t] = np.all(mask[:, t - k + 1 : t + 1] > 0.5, axis=1)

        masked_act = np.where(full_win_mask[:, None, :], act_k, -1.0)
        max_per_pos = masked_act.max(axis=-1)

        best_f = 0
        best_corr = -1.0
        for f_idx in range(act_k.shape[1]):
            f_vals = max_per_pos[:, f_idx]
            valid_pos = f_vals >= 0
            if np.sum(valid_pos) > 20 and np.std(f_vals[valid_pos]) > 1e-6:
                corr = float(np.corrcoef(f_vals[valid_pos], pred_xg_all[valid_pos])[0, 1])
                if corr > best_corr:
                    best_corr = corr
                    best_f = f_idx

        conv_weights = branch_modules[k].conv.weight[best_f].detach().cpu().numpy()

        f_pos_scores = max_per_pos[:, best_f]
        ranked_pos_indices = np.argsort(-f_pos_scores)

        top_motifs = []
        for pos_idx in ranked_pos_indices[:top_sequences_per_scale]:
            score = float(f_pos_scores[pos_idx])
            if score <= 0:
                continue
            best_t = int(np.argmax(masked_act[pos_idx, best_f, :]))
            ev_list = raw_sequences[pos_idx]
            step_to_ev = {ev["step"]: ev for ev in ev_list}
            motif_events = [step_to_ev[s] for s in range(best_t - k + 1, best_t + 1)]
            pattern_str = " + ".join(
                f"{ev['label_pt']} ({ev['x']:.0f},{ev['y']:.0f}->{ev['end_x']:.0f},{ev['end_y']:.0f}, dt={ev['delta_t']:.1f}s)"
                for ev in motif_events
            )
            row_meta = meta_df.iloc[pos_idx]
            top_motifs.append(
                {
                    "pos_idx": int(pos_idx),
                    "filter_idx": int(best_f),
                    "activation": score,
                    "team": str(row_meta["possession_team"]),
                    "season": str(row_meta["season"]),
                    "match_id": int(row_meta["match_id"]),
                    "possession": int(row_meta["possession"]),
                    "pred_xg": float(pred_xg_all[pos_idx]),
                    "real_xg": float(row_meta["possession_xg"]),
                    "will_shoot": int(row_meta["will_shoot"]),
                    "will_score": int(row_meta["will_score"]),
                    "pattern_description": pattern_str,
                    "events": motif_events,
                }
            )

        results[k] = {
            "kernel_size": k,
            "best_filter_idx": int(best_f),
            "corr_with_danger": best_corr,
            "weights": conv_weights,
            "top_motifs": top_motifs,
        }

    return results
