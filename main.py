from statsbombpy import sb
from utils.shot_stats import get_shot_distance, get_shot_angle

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import pandas as pd
import numpy as np

def get_match_shots(match_id: int) -> pd.DataFrame:
    df_events = sb.events(match_id=match_id)
    df_events = df_events.dropna(subset=['location']).copy()

    df_shots: pd.DataFrame = df_events[df_events["type"] == "Shot"].copy()
    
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


match_id = 3869685
df_shots = get_match_shots(match_id)

numeric_cols = ["distance", "angle", "under_pressure"]
categoric_cols = ["shot_body_part", "shot_technique"]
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
