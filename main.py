from statsbombpy import sb
from utils.shot_stats import get_shot_distance, get_shot_angle

import pandas as pd
import numpy as np

df = sb.events(match_id=3869685)
df = df.dropna(subset=['location']).copy()

df_shots = df[df["type"] == "Shot"].copy()

# pegando a coluna location em [X, Y]
df_shots[["x", "y"]] = df_shots["location"].apply(pd.Series)

df_shots["angle"] = df_shots.apply(lambda l: get_shot_angle(l["x"], l["y"]), axis=1)
df_shots["distance"] = df_shots.apply(lambda l: get_shot_distance(l["x"], l["y"]), axis=1)

print(df_shots[["player", "distance", "angle"]].head())
print("test")
