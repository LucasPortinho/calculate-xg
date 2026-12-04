"""
Análise de Série Temporal com StatsBombPy e PyTorch (Conv1D):
1. Valor de uma posse de bola (sequência evento a evento, T = 10)

Execução padrão (3 targets simultâneos: Chute, Gol e xG da Posse):
    python possession_value_cnn1d.py

Opções de linha de comando:
    python possession_value_cnn1d.py --mode multitask --seq-len 10 --epochs 25
    python possession_value_cnn1d.py --mode xg
    python possession_value_cnn1d.py --mode shot
"""

from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.possession_cnn1d import (
    PossessionValueCNN1D,
    analyze_learned_1d_filters,
    evaluate_possession_predictions,
    predict_possessions,
    predict_step_by_step_possession_value,
    train_possession_model,
)
from utils.possession_plot import (
    plot_evaluation_dashboard,
    plot_learned_1d_filter,
    plot_possession_step_by_step,
    plot_training_history,
)
from utils.possession_sequence import (
    FEATURE_LABELS_PT,
    FEATURE_NAMES,
    PossessionSequenceDataset,
    SequenceStandardScaler,
    build_possession_sequences,
    get_competition_events_multi_season,
    split_by_match,
)

warnings.filterwarnings("ignore", message="credentials were not supplied")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Valor de uma posse de bola (sequência evento a evento) com StatsBombPy e PyTorch Conv1D."
    )
    parser.add_argument("--country", type=str, default="Spain", help="País da competição StatsBomb")
    parser.add_argument("--division", type=str, default="La Liga", help="Divisão/Liga da competição StatsBomb")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=["2020/2021", "2019/2020", "2018/2019"],
        help="Temporadas a carregar via statsbombpy",
    )
    parser.add_argument("--seq-len", type=int, default=10, help="Comprimento T da sequência de eventos (padrão: 10)")
    parser.add_argument(
        "--mode",
        type=str,
        default="multitask",
        choices=["multitask", "shot", "goal", "xg"],
        help="Modo de saída do treinamento: multitask (os 3 targets), shot, goal ou xg",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Número máximo de épocas de treinamento")
    parser.add_argument("--batch-size", type=int, default=128, help="Tamanho do minibatch")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Taxa de aprendizado (AdamW)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join("models", "artifacts_possession_cnn1d"),
        help="Diretório para salvar pesos PyTorch, métricas e gráficos",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente de reprodutibilidade")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print("1. CARREGAMENTO DE EVENTOS STATSBOMB")
    print("=" * 80)
    t0 = time.time()
    df_events = get_competition_events_multi_season(
        country=args.country,
        division=args.division,
        seasons=args.seasons,
    )
    print(
        f"Competição: {args.country} - {args.division} | Temporadas: {', '.join(args.seasons)}\n"
        f"Eventos brutos carregados: {len(df_events):,} ({df_events['match_id'].nunique()} partidas) em {time.time() - t0:.1f}s"
    )

    print("\n" + "=" * 80)
    print(f"2. CONSTRUÇÃO DAS SEQUÊNCIAS EVENTO A EVENTO (T = {args.seq_len})")
    print("=" * 80)
    t1 = time.time()
    X, mask, y, meta_df, raw_sequences = build_possession_sequences(
        df_events,
        seq_len=args.seq_len,
        min_events=2,
    )
    print(f"Posses válidas construídas: {len(meta_df):,} em {time.time() - t1:.1f}s")
    print(f"Formato do tensor de entrada (N, C, T): {X.shape} -> {len(FEATURE_NAMES)} canais x {args.seq_len} eventos")
    print(f"Canais por evento: {', '.join(FEATURE_NAMES)}")
    print(
        f"Distribuição dos Targets:\n"
        f"  - Termina em Chute (will_shoot): {y[:, 0].mean() * 100:.2f}% ({int(y[:, 0].sum())} posses)\n"
        f"  - Termina em Gol   (will_score): {y[:, 1].mean() * 100:.2f}% ({int(y[:, 1].sum())} posses)\n"
        f"  - xG da Posse   (possession_xg): média = {y[:, 2].mean():.4f} | soma total = {y[:, 2].sum():.2f} xG"
    )

    train_idx, val_idx, test_idx = split_by_match(
        meta_df, val_size=0.15, test_size=0.20, random_state=args.seed
    )
    print(
        f"\nDivisão agrupada por partida (match_id):\n"
        f"  - Treino:    {len(train_idx):,} posses ({meta_df.iloc[train_idx]['match_id'].nunique()} jogos)\n"
        f"  - Validação: {len(val_idx):,} posses ({meta_df.iloc[val_idx]['match_id'].nunique()} jogos)\n"
        f"  - Teste:     {len(test_idx):,} posses ({meta_df.iloc[test_idx]['match_id'].nunique()} jogos)"
    )

    scaler = SequenceStandardScaler()
    X_train = scaler.fit_transform(X[train_idx], mask[train_idx])
    X_val = scaler.transform(X[val_idx], mask[val_idx])
    X_test = scaler.transform(X[test_idx], mask[test_idx])

    train_loader = DataLoader(
        PossessionSequenceDataset(X_train, mask[train_idx], y[train_idx]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        PossessionSequenceDataset(X_val, mask[val_idx], y[val_idx]),
        batch_size=256,
        shuffle=False,
    )
    test_loader = DataLoader(
        PossessionSequenceDataset(X_test, mask[test_idx], y[test_idx]),
        batch_size=256,
        shuffle=False,
    )

    print("\n" + "=" * 80)
    print(f"3. TREINAMENTO DA REDE CONV1D MULTI-ESCALA EM PYTORCH (modo: {args.mode})")
    print("=" * 80)
    model = PossessionValueCNN1D(
        in_channels=len(FEATURE_NAMES),
        branch_channels=32,
        hidden_dim=128,
        dropout=0.25,
    )
    model, history_df = train_possession_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        mode=args.mode,
        patience=7,
        verbose=True,
    )

    print("\n" + "=" * 80)
    print("4. AVALIAÇÃO NO CONJUNTO DE TESTE (3 TARGETS)")
    print("=" * 80)
    preds = predict_possessions(model, test_loader)
    metrics = evaluate_possession_predictions(preds)

    print(
        f"[Target 1 - Posse termina em Chute]\n"
        f"  ROC-AUC:  {metrics['shot_roc_auc']:.4f} | PR-AUC: {metrics['shot_pr_auc']:.4f}\n"
        f"  Log Loss: {metrics['shot_log_loss']:.4f} | Brier:  {metrics['shot_brier']:.4f}\n"
        f"  Taxa Real: {metrics['shot_base_rate']*100:.2f}% | Prob. Média Prevista: {metrics['shot_pred_mean']*100:.2f}%\n"
    )
    print(
        f"[Target 2 - Posse termina em Gol]\n"
        f"  ROC-AUC:  {metrics['goal_roc_auc']:.4f} | PR-AUC: {metrics['goal_pr_auc']:.4f}\n"
        f"  Log Loss: {metrics['goal_log_loss']:.4f} | Brier:  {metrics['goal_brier']:.4f}\n"
        f"  Taxa Real: {metrics['goal_base_rate']*100:.2f}% | Prob. Média Prevista: {metrics['goal_pred_mean']*100:.2f}%\n"
    )
    print(
        f"[Target 3 - Regressão do xG da Posse]\n"
        f"  MAE:      {metrics['xg_mae']:.4f} | RMSE: {metrics['xg_rmse']:.4f} | Spearman r: {metrics['xg_spearman']:.4f}\n"
        f"  Soma xG Real no Teste: {metrics['xg_real_sum']:.2f} | Soma xG Previsto: {metrics['xg_pred_sum']:.2f}"
    )

    print("\n" + "=" * 80)
    print("5. O QUE OS FILTROS 1D APRENDERAM (COMBINAÇÕES DE 2 A 4 EVENTOS)")
    print("=" * 80)
    test_meta = meta_df.iloc[test_idx].reset_index(drop=True)
    test_raw_seqs = [raw_sequences[i] for i in test_idx]
    motifs = analyze_learned_1d_filters(
        model=model,
        X_norm=X_test,
        mask=mask[test_idx],
        meta_df=test_meta,
        raw_sequences=test_raw_seqs,
        top_sequences_per_scale=3,
    )

    for k_size, info in motifs.items():
        print(
            f"\n-> Filtro Conv1D de tamanho k = {k_size} eventos "
            f"(Filtro #{info['best_filter_idx']}, correlação c/ perigo r = {info['corr_with_danger']:.3f}):"
        )
        for rank_i, m in enumerate(info["top_motifs"], start=1):
            desfecho = "GOL" if m["will_score"] else ("Chute" if m["will_shoot"] else "Sem chute")
            print(
                f"   #{rank_i} [{m['team']} - {m['season']}] "
                f"xG_prev={m['pred_xg']:.3f} | xG_real={m['real_xg']:.3f} ({desfecho})\n"
                f"      Sequência: {m['pattern_description']}"
            )

    goal_candidates = np.where((preds["y_goal"] == 1) & (test_meta["seq_events_used"].to_numpy() >= 4))[0]
    if len(goal_candidates) == 0:
        goal_candidates = np.where(preds["y_shot"] == 1)[0]
    best_cand = int(goal_candidates[np.argmax(preds["pred_xg"][goal_candidates])])
    orig_idx = int(test_idx[best_cand])

    step_df = predict_step_by_step_possession_value(
        model=model,
        scaler=scaler,
        X_raw_single=X[orig_idx],
        mask_single=mask[orig_idx],
        raw_events_single=raw_sequences[orig_idx],
    )
    row_example = test_meta.iloc[best_cand]
    print("\n" + "=" * 80)
    print(f"6. EVOLUÇÃO EVENTO A EVENTO — {row_example['possession_team']} ({row_example['season']})")
    print("=" * 80)
    print(
        step_df[["event_num", "label_pt", "player", "delta_t", "prob_shot", "prob_goal", "pred_xg"]].to_string(
            index=False
        )
    )

    ckpt_path = os.path.join(args.output_dir, "possession_cnn1d_weights.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scaler_mean": scaler.mean_,
            "scaler_std": scaler.std_,
            "feature_names": FEATURE_NAMES,
            "seq_len": args.seq_len,
            "metrics": metrics,
        },
        ckpt_path,
    )

    plot_training_history(history_df, save_path=os.path.join(args.output_dir, "training_history.png"))
    plot_evaluation_dashboard(preds, save_path=os.path.join(args.output_dir, "evaluation_dashboard.png"))
    plot_learned_1d_filter(
        motifs,
        FEATURE_LABELS_PT,
        kernel_size=3,
        save_path=os.path.join(args.output_dir, "learned_filter_k3.png"),
    )
    plot_possession_step_by_step(
        step_df,
        team_name=row_example["possession_team"],
        season=row_example["season"],
        real_xg=row_example["possession_xg"],
        will_shoot=row_example["will_shoot"],
        will_score=row_example["will_score"],
        save_path=os.path.join(args.output_dir, "possession_step_by_step.png"),
    )

    print(f"\nPesos e gráficos salvos em: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
