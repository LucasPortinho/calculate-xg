import matplotlib.pyplot as plt
from mplsoccer import VerticalPitch
import pandas as pd

def plot_shot(shot: pd.DataFrame):
    x_inicio = shot['location'][0]
    y_inicio = shot['location'][1]

    x_fim = shot['shot_end_location'][0]
    y_fim = shot['shot_end_location'][1]

    pitch = VerticalPitch(
        pitch_type='statsbomb', 
        half=True, 
        pitch_color='#22312b', 
        line_color='#c7d5cc'
    )

    fig, ax = pitch.draw(figsize=(8, 6))

    pitch.arrows(
        x_inicio, y_inicio, x_fim, y_fim, 
        ax=ax, 
        color='red',       
        width=2,           
        headwidth=5,      
        alpha=0.8          
    )

    pitch.scatter(
        x_inicio, y_inicio, 
        ax=ax, 
        color='white',     
        edgecolors='black',
        s=150,             
        zorder=3           
    )

    jogador = shot['player']
    xg = shot['shot_statsbomb_xg']
    plt.title(f"Chute de {jogador}\nxG(StatsBomb): {xg:.2f}", color='white', fontsize=14, fontweight='bold')

    fig.patch.set_facecolor('#22312b')

    plt.show()