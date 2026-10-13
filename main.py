from statsbombpy import sb

from utils.shot_stats import get_shot_distance, get_shot_angle
from utils.plot import plot_shot, plot_shots
from utils.dominant_foot import get_competition_players_dominant_foot
from utils.corr_matrix import get_corr_matrix
from utils.treat_data import fill_boolean

import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, log_loss, mean_absolute_error

from xgboost import XGBClassifier

import pandas as pd
import numpy as np

def get_competition_shots(country: str, division: str, season: str) -> pd.DataFrame:
    df_shots = sb.competition_events(
    country=country, 
    division=division, 
    season=season,
    filters={"type": "Shot"} 
    )

    df_shots = df_shots.dropna(subset=['location']).copy()
    df_shots = df_shots[df_shots['shot_type'] != 'Penalty']
    df_shots = df_shots.dropna(subset=["shot_body_part"])

    # pegando a coluna location em [X, Y]
    df_shots[["x", "y"]] = pd.DataFrame(df_shots["location"].tolist(), index=df_shots.index)

    # tratando os dados
    df_shots["angle"] = get_shot_angle(df_shots["x"], df_shots["y"])
    df_shots["distance"] = get_shot_distance(df_shots["x"], df_shots["y"])
    
    player_feet = get_competition_players_dominant_foot(country, division, season)
    df_shots["dominant_foot"] = df_shots["player_id"].map(player_feet).fillna("Unknown")
    
    df_shots["goal"] = np.where(df_shots["shot_outcome"] == "Goal", 1, 0)

    bool_attrs = [
        "under_pressure", "shot_deflected", "shot_one_on_one", 
        "shot_first_time", "shot_open_goal", "shot_follows_dribble"
    ]

    df_shots = fill_boolean(df_shots, bool_attrs)

    if "play_pattern" in df_shots.columns:
        df_shots['play_pattern'] = df_shots['play_pattern'].fillna('Regular Play')
    
    return df_shots


def get_multiple_seasons_shots(country: str, division: str, seasons: list[str]) -> pd.DataFrame:
    all_shots = []
    for season in seasons:
        df_season = get_competition_shots(country, division, season)
        df_season["season"] = season
        all_shots.append(df_season)
    
    return pd.concat(all_shots, ignore_index=True)

warnings.filterwarnings("ignore", message="credentials were not supplied")

log_reg_param_grid = [
    {
        'classifier__solver': ['saga'],
        'classifier__l1_ratio': [0.0, 1.0],  
        'classifier__C': [0.01, 0.1, 1.0, 10.0],
        'classifier__class_weight': [None, 'balanced'],
        'classifier__max_iter': [1000]
    }
]

xg_param_grid = [
    {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 4, 5],
        'classifier__learning_rate': [0.03, 0.1],
        'classifier__subsample': [0.8, 1.0],
        'classifier__colsample_bytree': [0.8, 1.0],
        'classifier__min_child_weight': [1, 3],
        'classifier__eval_metric': ['logloss'],
        'classifier__random_state': [42]
    }
]

if __name__ == '__main__':
    country = "Spain"
    division = "La Liga"
    seasons = ["2020/2021", "2019/2020", "2018/2019"]

    df_shots = get_multiple_seasons_shots(country, division, seasons)

    numeric_cols = ["distance", "angle", "under_pressure", "shot_deflected"]
    categoric_cols = ["shot_technique", "dominant_foot", "play_pattern"]
    X_attrs = [*numeric_cols, *categoric_cols]

    X = df_shots[X_attrs]
    y = df_shots["goal"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # transform data
    pre_processing = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoric_cols)
        ],
        remainder="passthrough"
    )

    model = LogisticRegression(random_state=42)
    
    pipeline_xg = Pipeline(
        steps=[
            ("pre_processing", pre_processing),
            ("classifier", model)
        ]
    )

    grid_search = GridSearchCV(
        estimator=pipeline_xg,
        param_grid=log_reg_param_grid,
        cv=5,
        scoring='neg_log_loss', 
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)
    best_estimator = grid_search.best_estimator_

    probas = best_estimator.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, probas)
    log = log_loss(y_test, probas)
    mae = mean_absolute_error(y_test, probas)

    print(f"AUC: {roc_auc:.4f}")
    print(f"Log Loss: {log:.4f}")
    print(f"MAE: {mae:.4f}")

    df_results = df_shots.loc[X_test.index, ["player", "shot_statsbomb_xg", "goal"]].copy()
    df_results["proba"] = probas
    df_results = df_results[["player", "proba", "shot_statsbomb_xg", "goal"]].rename(
        columns={"shot_statsbomb_xg": "real_xg"}
    )

    print("\n--- Resultados no conjunto de teste ---")
    print(df_results)

