import numpy as np

def get_shot_distance(x, y):
    return np.sqrt(
        np.square((120 - x)) + np.square((40 - y))
    )
