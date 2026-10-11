from statsbombpy import sb
from utils.shot_stats import get_shot_distance, get_shot_angle
from utils.plot import plot_shot
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import pandas as pd
import numpy as np

def get_competition_shots(country: str, division: str, season: str) -> pd.DataFrame:

    # Actually getting the data direct from the competition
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
    df_shots["goal"] = np.where(df_shots["shot_outcome"] == "Goal", 1, 0)

    if "under_pressure" in df_shots.columns:
        df_shots["under_pressure"] = df_shots["under_pressure"].fillna(0).astype(np.int32)
    else:
        df_shots["under_pressure"] = 0

    if "play_pattern" in df_shots.columns:
        df_shots['play_pattern'] = df_shots['play_pattern'].fillna('Regular Play')
    
    return df_shots

warnings.filterwarnings("ignore", message="credentials were not supplied")

if __name__ == '__main__':
    country="Germany"
    division="1. Bundesliga"
    season="2023/2024"
    df_shots = get_competition_shots(country, division, season)

    numeric_cols = ["distance", "angle", "under_pressure"]
    categoric_cols = ["shot_body_part", "shot_technique"]
    X_attrs = [*numeric_cols, *categoric_cols]

    X = df_shots[X_attrs]
    y = df_shots["goal"]

    shot = df_shots.iloc[0]
    plot_shot(shot)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # transform data
    pre_processing = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoric_cols)
        ],
        remainder="passthrough"
    )

    model = LogisticRegression()

    pipeline_xg = Pipeline(
        steps=[
            ("pre_processing", pre_processing),
            ("classifier", model)
        ]
    )

    pipeline_xg.fit(X_train, y_train)
    score = pipeline_xg.score(X_test, y_test)

    print(f"Score: {score:.2%}")
