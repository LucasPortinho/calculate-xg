import warnings

from utils.extract_data import get_multiple_seasons_shots
from utils.shot_stats import count_opponents_within_radius

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, log_loss, mean_absolute_error

warnings.filterwarnings("ignore", message="credentials were not supplied")

log_reg_param_grid = [
    {
        'classifier__solver': ['saga'],
        'classifier__l1_ratio': [0.0, 1.0],  
        'classifier__C': [0.01, 0.1, 1.0, 10.0],
        'classifier__class_weight': [None, 'balanced'],
        'classifier__max_iter': [1000]
    }
]

xg_param_grid = [
    {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 4, 5],
        'classifier__learning_rate': [0.03, 0.1],
        'classifier__subsample': [0.8, 1.0],
        'classifier__colsample_bytree': [0.8, 1.0],
        'classifier__min_child_weight': [1, 3],
        'classifier__eval_metric': ['logloss'],
        'classifier__random_state': [42]
    }
]

if __name__ == '__main__':
    country = "Spain"
    division = "La Liga"
    seasons = ["2020/2021", "2019/2020", "2018/2019"]

    df_shots = get_multiple_seasons_shots(country, division, seasons)

    df_shots["opponents_in_radius"] = df_shots.apply(
        lambda row: count_opponents_within_radius(row["shot_freeze_frame"], row["x"], row["y"], radius=3.0),
        axis=1
    )

    numeric_cols = ["distance", "angle", "under_pressure", "shot_deflected", "opponents_in_radius"]
    categoric_cols = ["shot_technique", "dominant_foot", "play_pattern"]
    X_attrs = [*numeric_cols, *categoric_cols]

    X = df_shots[X_attrs]
    y = df_shots["goal"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # transform data
    pre_processing = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoric_cols)
        ],
        remainder="passthrough"
    )

    model = LogisticRegression(random_state=42)
    
    pipeline_xg = Pipeline(
        steps=[
            ("pre_processing", pre_processing),
            ("classifier", model)
        ]
    )

    grid_search = GridSearchCV(
        estimator=pipeline_xg,
        param_grid=log_reg_param_grid,
        cv=5,
        scoring='neg_log_loss', 
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)
    best_estimator = grid_search.best_estimator_

    probas = best_estimator.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, probas)
    log = log_loss(y_test, probas)
    mae = mean_absolute_error(df_shots.loc[X_test.index, "shot_statsbomb_xg"], probas)

    print(f"AUC: {roc_auc:.4f}")
    print(f"Log Loss: {log:.4f}")
    print(f"MAE: {mae:.4f}")

    df_results = df_shots.loc[X_test.index, ["player", "shot_statsbomb_xg", "goal"]].copy()
    df_results["proba"] = probas
    df_results = df_results[["player", "proba", "shot_statsbomb_xg", "goal"]].rename(
        columns={"shot_statsbomb_xg": "real_xg"}
    )

    print("\n--- Resultados no conjunto de teste ---")
    print(df_results)
