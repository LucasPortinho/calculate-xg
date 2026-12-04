from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch
from sklearn.metrics import auc, precision_recall_curve, roc_curve

EVENT_COLORS = {
    "Passe": "#38bdf8",
    "Condução": "#fbbf24",
    "Drible": "#c084fc",
    "Recuperação": "#34d399",
    "Cruzamento": "#fb7185",
}
DEFAULT_EVENT_COLOR = "#cbd5e1"


def _get_event_color(label_pt: str) -> str:
    for key, color in EVENT_COLORS.items():
        if label_pt.startswith(key):
            return color
    return DEFAULT_EVENT_COLOR


def plot_training_history(
    history_df: pd.DataFrame,
    save_path: Optional[str] = None,
    show: bool = False,
) -> plt.Figure:
    """Plota a evolução das perdas de treino e validação nos 3 cabeçotes da Conv1D."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Treinamento da Rede Conv1D Multi-Escala (Valor da Posse)", fontsize=14, fontweight="bold")

    epochs = history_df["epoch"]

    ax = axes[0, 0]
    ax.plot(epochs, history_df["train_loss"], label="Treino", lw=2, color="#2563eb")
    ax.plot(epochs, history_df["val_loss"], label="Validação", lw=2, color="#dc2626")
    ax.set_title("Perda Multi-Tarefa Total")
    ax.set_xlabel("Época")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs, history_df["train_shot_bce"], label="Treino", lw=2, color="#2563eb")
    ax.plot(epochs, history_df["val_shot_bce"], label="Validação", lw=2, color="#dc2626")
    ax.set_title("Classificação: Posse Termina em Chute (BCE)")
    ax.set_xlabel("Época")
    ax.set_ylabel("BCE Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(epochs, history_df["train_goal_bce"], label="Treino", lw=2, color="#2563eb")
    ax.plot(epochs, history_df["val_goal_bce"], label="Validação", lw=2, color="#dc2626")
    ax.set_title("Classificação: Posse Termina em Gol (BCE)")
    ax.set_xlabel("Época")
    ax.set_ylabel("BCE Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(epochs, np.sqrt(history_df["train_xg_mse"]), label="Treino", lw=2, color="#2563eb")
    ax.plot(epochs, np.sqrt(history_df["val_xg_mse"]), label="Validação", lw=2, color="#dc2626")
    ax.set_title("Regressão: xG da Posse (RMSE)")
    ax.set_xlabel("Época")
    ax.set_ylabel("RMSE (xG)")
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_evaluation_dashboard(
    preds: Dict[str, np.ndarray],
    save_path: Optional[str] = None,
    show: bool = False,
) -> plt.Figure:
    """Plota curvas ROC, Precision-Recall e calibração por decis do xG da posse no teste."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Avaliação no Conjunto de Teste (Partidas Holdout - La Liga)", fontsize=14, fontweight="bold")

    y_shot, p_shot = preds["y_shot"], preds["prob_shot"]
    y_goal, p_goal = preds["y_goal"], preds["prob_goal"]
    y_xg, p_xg = preds["y_xg"], preds["pred_xg"]

    ax = axes[0]
    fpr_s, tpr_s, _ = roc_curve(y_shot, p_shot)
    fpr_g, tpr_g, _ = roc_curve(y_goal, p_goal)
    ax.plot(fpr_s, tpr_s, lw=2.2, color="#2563eb", label=f"Chute (AUC = {auc(fpr_s, tpr_s):.3f})")
    ax.plot(fpr_g, tpr_g, lw=2.2, color="#16a34a", label=f"Gol (AUC = {auc(fpr_g, tpr_g):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_title("Curvas ROC (Chute e Gol)")
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[1]
    prec_s, rec_s, _ = precision_recall_curve(y_shot, p_shot)
    prec_g, rec_g, _ = precision_recall_curve(y_goal, p_goal)
    ax.plot(rec_s, prec_s, lw=2.2, color="#2563eb", label=f"Chute (Base = {y_shot.mean()*100:.1f}%)")
    ax.plot(rec_g, prec_g, lw=2.2, color="#16a34a", label=f"Gol (Base = {y_goal.mean()*100:.2f}%)")
    ax.set_title("Curvas Precision-Recall")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    ax = axes[2]
    df_cal = pd.DataFrame({"pred_xg": p_xg, "real_xg": y_xg})
    df_cal["decile"] = pd.qcut(df_cal["pred_xg"].rank(method="first"), q=10, labels=False) + 1
    grouped = df_cal.groupby("decile", as_index=False).agg(
        pred_mean=("pred_xg", "mean"),
        real_mean=("real_xg", "mean"),
    )
    x_pos = np.arange(len(grouped))
    width = 0.38
    ax.bar(
        x_pos - width / 2,
        grouped["pred_mean"],
        width=width,
        label="xG Previsto (Conv1D)",
        color="#2563eb",
        alpha=0.85,
    )
    ax.bar(
        x_pos + width / 2,
        grouped["real_mean"],
        width=width,
        label="xG Real Médio",
        color="#f59e0b",
        alpha=0.85,
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"D{d}" for d in grouped["decile"]])
    ax.set_title("Calibração de xG da Posse por Decil")
    ax.set_xlabel("Decil de Perigo Previsto (D1=Menor -> D10=Maior)")
    ax.set_ylabel("xG Médio da Posse")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_possession_step_by_step(
    step_df: pd.DataFrame,
    team_name: str,
    season: str,
    real_xg: float,
    will_shoot: int,
    will_score: int,
    save_path: Optional[str] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Desenha no campo StatsBomb (mplsoccer) os eventos da posse e, ao lado,
    a evolução evento a evento de P(Chute), P(Gol) e xG Esperado da Posse.
    """
    fig = plt.figure(figsize=(15, 6.2), facecolor="#22312b")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.18)

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
    ax_pitch = fig.add_subplot(gs[0, 0])
    pitch.draw(ax=ax_pitch)

    seen_labels = set()
    for _, row in step_df.iterrows():
        color = _get_event_color(row["label_pt"])
        base_lbl = row["label_pt"]
        lbl_arg = base_lbl if base_lbl not in seen_labels else None
        seen_labels.add(base_lbl)

        dx = row["end_x"] - row["x"]
        dy = row["end_y"] - row["y"]
        if np.hypot(dx, dy) > 1.0:
            pitch.arrows(
                row["x"],
                row["y"],
                row["end_x"],
                row["end_y"],
                ax=ax_pitch,
                color=color,
                width=2.4,
                headwidth=5,
                headlength=5,
                alpha=0.92,
                zorder=3,
                label=lbl_arg,
            )
        else:
            pitch.scatter(
                row["x"],
                row["y"],
                ax=ax_pitch,
                color=color,
                edgecolors="white",
                s=130,
                zorder=4,
                label=lbl_arg,
            )

        pitch.scatter(
            row["x"],
            row["y"],
            ax=ax_pitch,
            color="#0f172a",
            edgecolors=color,
            s=190,
            lw=1.8,
            zorder=5,
        )
        ax_pitch.text(
            row["x"],
            row["y"],
            str(int(row["event_num"])),
            color="white",
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6,
        )

    desfecho_txt = "GOL!" if will_score else ("Chute" if will_shoot else "Sem Chute")
    ax_pitch.set_title(
        f"{team_name} ({season}) — Construção da Posse\nDesfecho Real: {desfecho_txt} | xG Real: {real_xg:.3f}",
        color="white",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_pitch.legend(
        facecolor="#1a2621",
        edgecolor="#c7d5cc",
        labelcolor="white",
        loc="lower left",
        fontsize=9,
    )

    ax_ts = fig.add_subplot(gs[0, 1])
    ax_ts.set_facecolor("#1a2621")
    steps = step_df["event_num"].to_numpy()
    x_labels = [f"{int(r['event_num'])}. {r['label_pt']}" for _, r in step_df.iterrows()]

    ax_ts.plot(
        steps,
        step_df["prob_shot"] * 100.0,
        marker="o",
        lw=2.5,
        color="#38bdf8",
        label="P(Terminar em Chute) [%]",
    )
    ax_ts.plot(
        steps,
        step_df["pred_xg"] * 100.0,
        marker="s",
        lw=2.5,
        color="#34d399",
        label="xG Esperado da Posse (x100)",
    )
    ax_ts.plot(
        steps,
        step_df["prob_goal"] * 100.0,
        marker="^",
        lw=2.0,
        ls="--",
        color="#fbbf24",
        label="P(Terminar em Gol) [%]",
    )

    ax_ts.set_xticks(steps)
    ax_ts.set_xticklabels(x_labels, rotation=32, ha="right", color="white", fontsize=9)
    ax_ts.tick_params(axis="y", colors="white")
    for spine in ax_ts.spines.values():
        spine.set_color("#c7d5cc")
    ax_ts.grid(alpha=0.2, color="#c7d5cc")
    ax_ts.set_ylabel("Valor / Probabilidade (%)", color="white", fontsize=11)
    ax_ts.set_title(
        "Valor da Posse Evento a Evento (Saída da Conv1D)",
        color="white",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_ts.legend(facecolor="#22312b", edgecolor="#c7d5cc", labelcolor="white", fontsize=9.5)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_learned_1d_filter(
    motifs_by_k: Dict[int, Dict],
    feature_labels_pt: List[str],
    kernel_size: int = 3,
    save_path: Optional[str] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Visualiza o que um filtro convolucional 1D (ex: k=3) aprendeu:
      - Esquerda: Heatmap dos pesos (13 Canais x Passos do Kernel)
      - Direita: As 3 sub-sequências reais de k eventos no conjunto de teste que mais ativaram o filtro
    """
    info = motifs_by_k[kernel_size]
    weights = info["weights"]
    top_motifs = info["top_motifs"][:3]

    fig = plt.figure(figsize=(15.5, 6.4), facecolor="#22312b")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.22)

    ax_w = fig.add_subplot(gs[0, 0])
    vmax = float(np.max(np.abs(weights))) + 1e-6
    im = ax_w.imshow(weights, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax_w.set_yticks(np.arange(len(feature_labels_pt)))
    ax_w.set_yticklabels(feature_labels_pt, color="white", fontsize=9.5)
    step_names = [
        f"Passo {i + 1}\n(t-{kernel_size - 1 - i})" if i < kernel_size - 1 else f"Passo {kernel_size}\n(t)"
        for i in range(kernel_size)
    ]
    ax_w.set_xticks(np.arange(kernel_size))
    ax_w.set_xticklabels(step_names, color="white", fontsize=10)
    ax_w.set_title(
        f"Pesos do Filtro 1D (k={kernel_size}, Filtro #{info['best_filter_idx']})\n"
        f"Correlação c/ Perigo (xG): r = {info['corr_with_danger']:.3f}",
        color="white",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax_w, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

    ax_p = fig.add_subplot(gs[0, 1])
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#22312b", line_color="#c7d5cc")
    pitch.draw(ax=ax_p)

    palette = ["#38bdf8", "#fbbf24", "#fb7185"]
    for idx_m, motif in enumerate(top_motifs):
        col = palette[idx_m % len(palette)]
        chain_names = " -> ".join(ev["label_pt"] for ev in motif["events"])
        lbl = f"#{idx_m+1} {motif['team']}: {chain_names} (xG={motif['pred_xg']:.2f})"
        for s_i, ev in enumerate(motif["events"]):
            dx = ev["end_x"] - ev["x"]
            dy = ev["end_y"] - ev["y"]
            cur_lbl = lbl if s_i == 0 else None
            if np.hypot(dx, dy) > 1.0:
                pitch.arrows(
                    ev["x"],
                    ev["y"],
                    ev["end_x"],
                    ev["end_y"],
                    ax=ax_p,
                    color=col,
                    width=2.5,
                    headwidth=5,
                    headlength=5,
                    alpha=0.9,
                    zorder=4,
                    label=cur_lbl,
                )
            else:
                pitch.scatter(
                    ev["x"],
                    ev["y"],
                    ax=ax_p,
                    color=col,
                    edgecolors="white",
                    s=120,
                    zorder=4,
                    label=cur_lbl,
                )
            ax_p.text(
                ev["x"],
                ev["y"],
                f"{idx_m+1}.{s_i+1}",
                color="white",
                fontsize=8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", edgecolor=col, lw=1.2),
                zorder=6,
            )

    ax_p.set_title(
        f"Top {len(top_motifs)} Combinações Reais de {kernel_size} Eventos que Ativaram o Filtro",
        color="white",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_p.legend(
        facecolor="#1a2621",
        edgecolor="#c7d5cc",
        labelcolor="white",
        loc="lower left",
        fontsize=8.5,
    )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
