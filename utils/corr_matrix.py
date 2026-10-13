import pandas as pd

def get_corr_matrix(df: pd.DataFrame):
    corr_matrix = df.corr(numeric_only=True)
    print(corr_matrix["goal"].sort_values(ascending=True))

