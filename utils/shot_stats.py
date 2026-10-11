import numpy as np

LEFT_BAR_Y = 36
RIGHT_BAR_Y = 44

def get_shot_distance(x, y):
    return np.sqrt(
        np.square((120 - x)) + np.square((40 - y))
    )

def get_shot_angle(x, y):

    left_bar_angle = np.arctan2(LEFT_BAR_Y - y, 120 - x)
    right_bar_angle = np.arctan2(RIGHT_BAR_Y - y, 120 - x)

    rad_angle = np.abs(left_bar_angle - right_bar_angle)
    degree_angle = np.degrees(rad_angle)
    return degree_angle
