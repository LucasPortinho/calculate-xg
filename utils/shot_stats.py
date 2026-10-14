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

def count_opponents_within_radius(freeze_frame, shooter_x: float, shooter_y: float, radius: float = 3.0) -> int:
    if not isinstance(freeze_frame, list):
        return 0
    
    count = 0
    for player in freeze_frame:
        if not player.get("teammate", False):
            loc = player.get("location")
            if loc and len(loc) >= 2:
                px, py = loc[0], loc[1]
                dist = np.sqrt((px - shooter_x) ** 2 + (py - shooter_y) ** 2)
                if dist <= radius:
                    count += 1
    return count

