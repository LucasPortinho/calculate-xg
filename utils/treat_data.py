from typing import List
import pandas as pd
import numpy as np

def fill_boolean(df: pd.DataFrame, attrs: List[str]):
    for attr in attrs:
        if attr in df.columns:
            df[attr] = df[attr].fillna(0).astype(np.int32)
        else:
            df[attr] = 0

    return df