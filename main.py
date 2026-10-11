from statsbombpy import sb
from utils.shot_stats import get_shot_distance, get_shot_angle

import pandas as pd
import numpy as np

def get_match_shots(match_id: int) -> pd.DataFrame:
    df_events = sb.events(match_id=match_id)
    df_events = df_events.dropna(subset=['location']).copy()

    df_shots: pd.DataFrame = df_events[df_events["type"] == "Shot"].copy()

    # pegando a coluna location em [X, Y]
    df_shots[["x", "y"]] = df_shots["location"].apply(pd.Series)

    df_shots["angle"] = df_shots.apply(lambda l: get_shot_angle(l["x"], l["y"]), axis=1)
    df_shots["distance"] = df_shots.apply(lambda l: get_shot_distance(l["x"], l["y"]), axis=1)
    df_shots["under_pressure"] = df_shots["under_pressure"].fillna(0).astype(np.int32)
    return df_shots

match_id = 3869685
useful_attrs = ["player", "distance", "angle", "shot_body_part", "shot_technique", "under_pressure"]

df_shots = get_match_shots(match_id)
print(df_shots)
