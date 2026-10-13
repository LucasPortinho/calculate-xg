from statsbombpy import sb

from utils.treat_data import fill_boolean
from utils.dominant_foot import get_competition_players_dominant_foot
from utils.shot_stats import get_shot_angle, get_shot_distance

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