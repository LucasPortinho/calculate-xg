from statsbombpy import sb
from utils.shot_stats import get_shot_distance, get_shot_angle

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
useful_attrs = ["player", "x", "y", "distance", "angle", "shot_body_part", "shot_technique", "under_pressure"]

df_shots = get_match_shots(match_id)
print(df_shots[useful_attrs])
