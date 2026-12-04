from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from statsbombpy import sb
from torch.utils.data import Dataset

from utils.shot_stats import get_shot_angle, get_shot_distance

warnings.filterwarnings("ignore", message="credentials were not supplied")

# Tipos de eventos ativos da posse considerados na sequência
ALLOWED_POSSESSION_EVENT_TYPES = {
    "Pass",
    "Carry",
    "Dribble",
    "Ball Recovery",
    "Interception",
}

FEATURE_NAMES = [
    "x",
    "y",
    "end_x",
    "end_y",
    "distance_to_goal",
    "angle_to_goal",
    "delta_t",
    "under_pressure",
    "type_pass",
    "type_carry",
    "type_dribble",
    "type_recovery",
    "type_cross",
]

FEATURE_LABELS_PT = [
    "x inicial",
    "y inicial",
    "end_x final",
    "end_y final",
    "Distância p/ gol",
    "Ângulo p/ gol (°)",
    "Delta t (s)",
    "Sob pressão",
    "Passe",
    "Condução",
    "Drible",
    "Recuperação",
    "Cruzamento",
]

CONTINUOUS_CHANNEL_INDICES = [0, 1, 2, 3, 4, 5, 6]
BINARY_CHANNEL_INDICES = [7, 8, 9, 10, 11, 12]


def parse_timestamp_seconds(df: pd.DataFrame) -> np.ndarray:
    """Converte a coluna 'timestamp' (HH:MM:SS.fff) em segundos dentro do período."""
    if "timestamp" in df.columns:
        ts = df["timestamp"].astype(str)
        parts = ts.str.split(":", expand=True)
        if parts.shape[1] == 3:
            hours = pd.to_numeric(parts[0], errors="coerce").fillna(0.0).to_numpy()
            minutes = pd.to_numeric(parts[1], errors="coerce").fillna(0.0).to_numpy()
            seconds = pd.to_numeric(parts[2], errors="coerce").fillna(0.0).to_numpy()
            return hours * 3600.0 + minutes * 60.0 + seconds

    minute = pd.to_numeric(df.get("minute", 0), errors="coerce").fillna(0.0).to_numpy()
    second = pd.to_numeric(df.get("second", 0), errors="coerce").fillna(0.0).to_numpy()
    return minute * 60.0 + second


def _fetch_single_match_events(match_id: int, season: str) -> pd.DataFrame:
    """Baixa os eventos de uma partida via statsbombpy adicionando match_id e season."""
    df_ev = sb.events(match_id=match_id)
    df_ev = df_ev.copy()
    df_ev["match_id"] = int(match_id)
    df_ev["season"] = season
    return df_ev


def get_competition_events_multi_season(
    country: str = "Spain",
    division: str = "La Liga",
    seasons: Optional[List[str]] = None,
    max_workers: int = 12,
) -> pd.DataFrame:
    """
    Baixa todos os eventos das temporadas especificadas via statsbombpy.
    Usa ThreadPoolExecutor sobre sb.matches + sb.events para evitar problemas
    de multiprocessing.spawn no Windows (tanto via terminal quanto em Jupyter Notebook).
    """
    if seasons is None:
        seasons = ["2020/2021", "2019/2020", "2018/2019"]

    comps = sb.competitions()
    tasks: List[Tuple[int, str]] = []
    for season in seasons:
        row = comps[
            (comps["country_name"] == country)
            & (comps["competition_name"] == division)
            & (comps["season_name"] == season)
        ]
        if row.empty:
            raise ValueError(
                f"Competição não encontrada no StatsBomb Open Data: {country} - {division} ({season})"
            )
        comp_id = int(row["competition_id"].iloc[0])
        season_id = int(row["season_id"].iloc[0])
        matches_df = sb.matches(competition_id=comp_id, season_id=season_id)
        for mid in matches_df["match_id"].tolist():
            tasks.append((int(mid), season))

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_fetch_single_match_events, mid, s) for mid, s in tasks]
        for fut in as_completed(futures):
            frames.append(fut.result())

    df_all = pd.concat(frames, ignore_index=True)
    if "period" in df_all.columns:
        df_all = df_all[df_all["period"] != 5].copy()
    return df_all


def _extract_xy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai de forma vetorizada x, y, end_x e end_y para os eventos válidos."""
    df = df.copy()

    loc_list = df["location"].tolist()
    coords = np.array(
        [
            loc[:2] if isinstance(loc, (list, tuple)) and len(loc) >= 2 else [np.nan, np.nan]
            for loc in loc_list
        ],
        dtype=np.float32,
    )
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    end_x = coords[:, 0].copy()
    end_y = coords[:, 1].copy()

    if "pass_end_location" in df.columns:
        is_pass = (df["type"] == "Pass").to_numpy()
        pass_locs = df["pass_end_location"].tolist()
        for idx in np.where(is_pass)[0]:
            ploc = pass_locs[idx]
            if isinstance(ploc, (list, tuple)) and len(ploc) >= 2:
                end_x[idx] = float(ploc[0])
                end_y[idx] = float(ploc[1])

    if "carry_end_location" in df.columns:
        is_carry = (df["type"] == "Carry").to_numpy()
        carry_locs = df["carry_end_location"].tolist()
        for idx in np.where(is_carry)[0]:
            cloc = carry_locs[idx]
            if isinstance(cloc, (list, tuple)) and len(cloc) >= 2:
                end_x[idx] = float(cloc[0])
                end_y[idx] = float(cloc[1])

    df["end_x"] = end_x
    df["end_y"] = end_y
    return df


def classify_event_category_pt(event_type: str, is_cross: bool) -> str:
    """Rótulo legível em português para cada um dos 5 tipos de evento da posse."""
    if event_type == "Pass":
        return "Cruzamento" if is_cross else "Passe"
    if event_type == "Carry":
        return "Condução"
    if event_type == "Dribble":
        return "Drible"
    return "Recuperação"


def build_possession_sequences(
    df_events: pd.DataFrame,
    seq_len: int = 10,
    min_events: int = 2,
    min_carry_distance: float = 1.0,
    max_delta_t: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, List[List[Dict]]]:
    """
    Constrói o dataset de sequências evento a evento por posse de bola.

    Cuidados metodológicos (anti-leakage):
      1. Os 3 targets da posse (will_shoot, will_score, possession_xg) são extraídos dos
         chutes (exceto pênaltis) realizados pela equipe detentora da posse.
      2. A sequência de entrada contém estritamente os 5 tipos de ações de construção
         (Passe, Condução, Drible, Recuperação, Cruzamento) ANTERIORES ao primeiro chute
         (index < first_shot_index), sem eventos terminais de perda/falta e sem micro-toques
         estáticos de condução (< 1 jarda).

    Retorna:
        X: array float32 de shape (N, C=13, T=seq_len)
        mask: array float32 de shape (N, T=seq_len) indicando passos reais (1) vs padding (0)
        y: array float32 de shape (N, 3) -> [will_shoot, will_score, possession_xg]
        meta_df: DataFrame com metadados de cada posse
        raw_sequences: lista detalhando cada evento da janela T para plots e inspeção dos filtros 1D
    """
    required_cols = {"match_id", "index", "possession", "possession_team", "team", "type", "location"}
    missing = required_cols - set(df_events.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes em df_events: {missing}")

    df = df_events.sort_values(["match_id", "index"], kind="mergesort").reset_index(drop=True)
    df["time_sec"] = parse_timestamp_seconds(df)

    # 1. Identificar posses de pênalti e computar targets dos chutes por (match_id, possession)
    is_team_pos = df["team"] == df["possession_team"]
    shot_rows = df.loc[(df["type"] == "Shot") & is_team_pos].copy()

    if "shot_type" in shot_rows.columns:
        penalty_possessions = set(
            shot_rows.loc[shot_rows["shot_type"] == "Penalty", ["match_id", "possession"]]
            .itertuples(index=False, name=None)
        )
        valid_shots = shot_rows[shot_rows["shot_type"] != "Penalty"].copy()
    else:
        penalty_possessions = set()
        valid_shots = shot_rows.copy()

    valid_shots["xg_val"] = (
        pd.to_numeric(valid_shots.get("shot_statsbomb_xg", 0.0), errors="coerce")
        .fillna(0.0)
        .clip(0.0, 1.0)
    )
    valid_shots["is_goal"] = (valid_shots.get("shot_outcome", "") == "Goal").astype(int)

    shot_targets: Dict[Tuple[int, int], Tuple[int, int, float, float, int]] = {}
    if not valid_shots.empty:
        for (mid, pos_id), grp in valid_shots.groupby(["match_id", "possession"], sort=False):
            first_shot_idx = int(grp["index"].min())
            will_shoot = 1
            will_score = int(grp["is_goal"].max() > 0)
            # União probabilística mantém o xG esperado da posse bem definido em [0, 1] mesmo em rebotes
            pos_xg_union = float(1.0 - np.prod(1.0 - grp["xg_val"].to_numpy()))
            pos_xg_sum = float(grp["xg_val"].sum())
            shot_targets[(int(mid), int(pos_id))] = (
                will_shoot,
                will_score,
                pos_xg_union,
                pos_xg_sum,
                first_shot_idx,
            )

    # 2. Filtrar apenas os 5 tipos de eventos de construção da equipe com a posse
    active_mask = (
        is_team_pos
        & df["type"].isin(ALLOWED_POSSESSION_EVENT_TYPES)
        & df["location"].notna()
    )
    df_active = df.loc[active_mask].copy()
    df_active = _extract_xy_columns(df_active)
    df_active = df_active.dropna(subset=["x", "y", "end_x", "end_y"]).reset_index(drop=True)

    # Remove conduções estacionárias (< min_carry_distance jardas) registradas como mero ajuste antes do chute
    carry_dist = np.hypot(
        df_active["end_x"].to_numpy() - df_active["x"].to_numpy(),
        df_active["end_y"].to_numpy() - df_active["y"].to_numpy(),
    )
    keep_non_trivial = (df_active["type"] != "Carry").to_numpy() | (carry_dist >= min_carry_distance)
    df_active = df_active.loc[keep_non_trivial].reset_index(drop=True)

    # Canais geométricos e categóricos vetorizados (reaproveitando utils.shot_stats do projeto)
    end_x_arr = df_active["end_x"].to_numpy(dtype=np.float32)
    end_y_arr = df_active["end_y"].to_numpy(dtype=np.float32)
    df_active["distance_to_goal"] = get_shot_distance(end_x_arr, end_y_arr).astype(np.float32)
    df_active["angle_to_goal"] = get_shot_angle(end_x_arr, end_y_arr).astype(np.float32)

    if "under_pressure" in df_active.columns:
        df_active["under_pressure_bin"] = (
            df_active["under_pressure"].fillna(False).astype(bool).astype(np.float32)
        )
    else:
        df_active["under_pressure_bin"] = np.float32(0.0)

    if "pass_cross" in df_active.columns:
        is_cross_arr = df_active["pass_cross"].fillna(False).astype(bool).to_numpy()
    else:
        is_cross_arr = np.zeros(len(df_active), dtype=bool)

    ev_type_arr = df_active["type"].to_numpy()
    df_active["type_pass"] = ((ev_type_arr == "Pass") & (~is_cross_arr)).astype(np.float32)
    df_active["type_carry"] = (ev_type_arr == "Carry").astype(np.float32)
    df_active["type_dribble"] = (ev_type_arr == "Dribble").astype(np.float32)
    df_active["type_recovery"] = np.isin(ev_type_arr, ["Ball Recovery", "Interception"]).astype(np.float32)
    df_active["type_cross"] = ((ev_type_arr == "Pass") & is_cross_arr).astype(np.float32)

    feature_cols_no_dt = [
        "x",
        "y",
        "end_x",
        "end_y",
        "distance_to_goal",
        "angle_to_goal",
        "under_pressure_bin",
        "type_pass",
        "type_carry",
        "type_dribble",
        "type_recovery",
        "type_cross",
    ]
    feat_matrix_no_dt = df_active[feature_cols_no_dt].to_numpy(dtype=np.float32)
    idx_arr = df_active["index"].to_numpy(dtype=np.int64)
    period_arr = (
        df_active["period"].to_numpy(dtype=np.int64)
        if "period" in df_active.columns
        else np.ones(len(df_active), dtype=np.int64)
    )
    time_arr = df_active["time_sec"].to_numpy(dtype=np.float64)
    player_arr = (
        df_active["player"].fillna("Desconhecido").to_numpy()
        if "player" in df_active.columns
        else np.full(len(df_active), "Desconhecido")
    )
    play_pattern_arr = (
        df_active["play_pattern"].fillna("Regular Play").to_numpy()
        if "play_pattern" in df_active.columns
        else np.full(len(df_active), "Regular Play")
    )
    season_arr = (
        df_active["season"].fillna("").to_numpy()
        if "season" in df_active.columns
        else np.full(len(df_active), "")
    )
    team_arr = df_active["possession_team"].fillna("").to_numpy()

    X_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    y_list: List[Tuple[float, float, float]] = []
    meta_records: List[Dict] = []
    raw_sequences: List[List[Dict]] = []

    grouped = df_active.groupby(["match_id", "possession"], sort=False).indices

    for (mid, pos_id), row_indices in grouped.items():
        key = (int(mid), int(pos_id))
        if key in penalty_possessions:
            continue

        target_info = shot_targets.get(key)
        if target_info is not None:
            will_shoot, will_score, pos_xg, pos_xg_sum, first_shot_idx = target_info
            valid_rows = row_indices[idx_arr[row_indices] < first_shot_idx]
        else:
            will_shoot, will_score, pos_xg, pos_xg_sum = 0, 0, 0.0, 0.0
            valid_rows = row_indices

        n_total = len(valid_rows)
        if n_total < min_events:
            continue

        # Calcula delta_t ao longo da posse antes de selecionar os últimos T eventos
        times_pos = time_arr[valid_rows]
        periods_pos = period_arr[valid_rows]
        dt_pos = np.zeros(n_total, dtype=np.float32)
        if n_total > 1:
            raw_dt = np.diff(times_pos)
            same_period = periods_pos[1:] == periods_pos[:-1]
            raw_dt = np.where(same_period & (raw_dt >= 0.0), raw_dt, 0.0)
            dt_pos[1:] = np.clip(raw_dt, 0.0, max_delta_t).astype(np.float32)

        window_rows = valid_rows[-seq_len:]
        window_dt = dt_pos[-seq_len:]
        L = len(window_rows)

        seq_tensor = np.zeros((len(FEATURE_NAMES), seq_len), dtype=np.float32)
        seq_mask = np.zeros(seq_len, dtype=np.float32)

        sub_no_dt = feat_matrix_no_dt[window_rows]  # (L, 12)
        start_pos = seq_len - L
        seq_tensor[0:6, start_pos:] = sub_no_dt[:, 0:6].T
        seq_tensor[6, start_pos:] = window_dt
        seq_tensor[7:, start_pos:] = sub_no_dt[:, 6:].T
        seq_mask[start_pos:] = 1.0

        X_list.append(seq_tensor)
        mask_list.append(seq_mask)
        y_list.append((float(will_shoot), float(will_score), float(pos_xg)))

        ev_details: List[Dict] = []
        labels_chain: List[str] = []
        for k_idx, r_idx in enumerate(window_rows):
            lbl = classify_event_category_pt(str(ev_type_arr[r_idx]), bool(is_cross_arr[r_idx]))
            labels_chain.append(lbl)
            ev_details.append(
                {
                    "step": start_pos + k_idx,
                    "event_type": str(ev_type_arr[r_idx]),
                    "label_pt": lbl,
                    "player": str(player_arr[r_idx]),
                    "x": float(sub_no_dt[k_idx, 0]),
                    "y": float(sub_no_dt[k_idx, 1]),
                    "end_x": float(sub_no_dt[k_idx, 2]),
                    "end_y": float(sub_no_dt[k_idx, 3]),
                    "distance": float(sub_no_dt[k_idx, 4]),
                    "angle": float(sub_no_dt[k_idx, 5]),
                    "delta_t": float(window_dt[k_idx]),
                    "under_pressure": int(sub_no_dt[k_idx, 6]),
                }
            )

        raw_sequences.append(ev_details)
        last_r = window_rows[-1]
        meta_records.append(
            {
                "match_id": int(mid),
                "season": str(season_arr[last_r]),
                "possession": int(pos_id),
                "possession_team": str(team_arr[last_r]),
                "play_pattern": str(play_pattern_arr[last_r]),
                "n_events_total": int(n_total),
                "seq_events_used": int(L),
                "final_end_x": float(sub_no_dt[-1, 2]),
                "final_end_y": float(sub_no_dt[-1, 3]),
                "will_shoot": int(will_shoot),
                "will_score": int(will_score),
                "possession_xg": float(pos_xg),
                "possession_xg_sum": float(pos_xg_sum),
                "sequence_summary": " -> ".join(labels_chain[-4:]),
            }
        )

    X = np.stack(X_list, axis=0)
    mask = np.stack(mask_list, axis=0)
    y = np.array(y_list, dtype=np.float32)
    meta_df = pd.DataFrame(meta_records)
    return X, mask, y, meta_df, raw_sequences


class SequenceStandardScaler:
    """
    Normaliza apenas os canais contínuos (x, y, end_x, end_y, distância, ângulo, delta_t)
    usando estatísticas exclusivas dos passos válidos (mask == 1) no treino.
    """

    def __init__(self, continuous_indices: Optional[List[int]] = None):
        self.continuous_indices = (
            continuous_indices if continuous_indices is not None else CONTINUOUS_CHANNEL_INDICES
        )
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, mask: np.ndarray) -> "SequenceStandardScaler":
        valid_bool = mask.astype(bool)
        means = np.zeros(len(self.continuous_indices), dtype=np.float32)
        stds = np.ones(len(self.continuous_indices), dtype=np.float32)

        for i, ch in enumerate(self.continuous_indices):
            vals = X[:, ch, :][valid_bool]
            means[i] = float(np.mean(vals))
            s = float(np.std(vals))
            stds[i] = s if s > 1e-6 else 1.0

        self.mean_ = means
        self.std_ = stds
        return self

    def transform(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("SequenceStandardScaler precisa ser ajustado com fit() antes de transform().")

        X_out = X.copy()
        valid_float = mask[:, None, :]
        for i, ch in enumerate(self.continuous_indices):
            X_out[:, ch : ch + 1, :] = (
                (X_out[:, ch : ch + 1, :] - self.mean_[i]) / self.std_[i]
            ) * valid_float

        X_out *= valid_float
        return X_out

    def fit_transform(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self.fit(X, mask).transform(X, mask)


def split_by_match(
    meta_df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Divide índices de posses agrupando por match_id para evitar vazamento entre jogos."""
    indices = np.arange(len(meta_df))
    groups = meta_df["match_id"].to_numpy()

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(indices, groups=groups))

    rel_val_size = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val_size, random_state=random_state + 1)
    sub_train_idx, sub_val_idx = next(
        gss_val.split(train_val_idx, groups=groups[train_val_idx])
    )

    train_idx = train_val_idx[sub_train_idx]
    val_idx = train_val_idx[sub_val_idx]
    return train_idx, val_idx, test_idx


class PossessionSequenceDataset(Dataset):
    """Dataset PyTorch retornando (X_seq, mask, targets)."""

    def __init__(self, X: np.ndarray, mask: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.mask = torch.as_tensor(mask, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.mask[idx], self.y[idx]
