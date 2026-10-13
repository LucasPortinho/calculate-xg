from statsbombpy import sb
import pandas as pd
import numpy as np

def get_competition_players_dominant_foot(country: str, division: str, season: str, min_passes: int = 30) -> pd.Series:
    df_passes: pd.DataFrame = sb.competition_events(
        country=country, 
        division=division, 
        season=season,
        filters={"type": "Pass"}
    )

    if df_passes.empty or "pass_body_part" not in df_passes.columns:
        return pd.Series(dtype=str)

    df_passes = df_passes.dropna(subset=["pass_body_part", "player_id"]).copy()
    foot_passes = df_passes[df_passes["pass_body_part"].isin(["Right Foot", "Left Foot"])]

    stats = foot_passes.groupby("player_id")["pass_body_part"].agg(
        total="count",
        right=lambda x: (x == "Right Foot").sum()
    )

    stats["right_ratio"] = stats["right"] / stats["total"]

    def classify(row):
        if row["total"] < min_passes:
            return "Unknown"
        if row["right_ratio"] >= 0.70:
            return "Right"
        if row["right_ratio"] <= 0.30:
            return "Left"
        return "Both"

    return stats.apply(classify, axis=1)


