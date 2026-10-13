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


def plot_shots(df_shots: pd.DataFrame):
    pitch = VerticalPitch(
        pitch_type='statsbomb', 
        half=True, 
        pitch_color='#22312b', 
        line_color='#c7d5cc'
    )

    fig, ax = pitch.draw(figsize=(10, 8))

    no_goals = df_shots[df_shots['goal'] == 0]
    goals = df_shots[df_shots['goal'] == 1]

    pitch.scatter(
        no_goals['x'], no_goals['y'],
        ax=ax,
        color='#e74c3c',
        edgecolors='#c0392b',
        s=35,
        alpha=0.55,
        label=f'Não Gol ({len(no_goals)})',
        zorder=2
    )

    pitch.scatter(
        goals['x'], goals['y'],
        ax=ax,
        color='#2ecc71',
        edgecolors='white',
        s=110,
        alpha=0.9,
        label=f'Gol ({len(goals)})',
        zorder=3
    )

    ax.legend(
        facecolor='#22312b', 
        edgecolor='#c7d5cc', 
        labelcolor='white', 
        loc='lower left', 
        fontsize=11
    )
    ax.set_title(
        f"Mapa de Finalizações ({len(df_shots)} chutes | {len(goals)} gols)", 
        color='white', 
        fontsize=15, 
        fontweight='bold', 
        pad=15
    )
    fig.patch.set_facecolor('#22312b')

    plt.tight_layout()
    plt.show()