from datetime import datetime, timezone
from pathlib import Path
import joblib, mlflow, numpy as np, pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
# Return a default fallback value when no threshold or override is supplied.
def _default_estimator(random_state=42):
    return RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1)

def prepare_retrain_splits(cleaned_train_df, later_df, *, date_col='date', retrain_fraction=0.70):
    sl = later_df.sort_values(date_col).reset_index(drop=True)
    idx = max(1, min(int(len(sl)*retrain_fraction), len(sl)-1))
    return pd.concat([cleaned_train_df, sl.iloc[:idx]], ignore_index=True), sl.iloc[idx:]
# Compare v1 and v2 MAE on the last 30 days and log results and artifacts to MLflow.
def promote_to_champion_if_qualified(*, v1_model, v2_model, eval_last_30_df, target_col='litres_per_day', promotion_threshold=0.10, experiment_name='MP206_Fuel_Sales', registered_model_name='fuel-sales-regressor', v2_artifact_path='artifacts/model_v2.joblib', champion_artifact_path='artifacts/model_champion.joblib'):
    y = eval_last_30_df[target_col].to_numpy(dtype='float64')
    m1 = float(mean_absolute_error(y, np.asarray(v1_model.predict(eval_last_30_df), dtype='float64')))
    m2 = float(mean_absolute_error(y, np.asarray(v2_model.predict(eval_last_30_df), dtype='float64')))
    red = (m1 - m2) / m1 if m1 > 0 else 0.0
    prom = bool(red >= promotion_threshold)
    Path(v2_artifact_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(v2_model, v2_artifact_path)
    mlflow.set_experiment(experiment_name)
    cl = MlflowClient()
    with mlflow.start_run(run_name='v2_retrain_evaluation') as run:
        mlflow.log_metric('v1_mae_last_30', m1)
        mlflow.log_metric('v2_mae_last_30', m2)
        mlflow.log_metric('relative_mae_reduction', red)
        mlflow.log_metric('promotion_threshold', promotion_threshold)
        mlflow.log_param('promoted', prom)
        mlflow.sklearn.log_model(v2_model, artifact_path='model')
        if prom:
            Path(champion_artifact_path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(v2_model, champion_artifact_path)
            mv = mlflow.register_model(f'runs:/{run.info.run_id}/model', registered_model_name)
            cl.set_registered_model_alias(registered_model_name, 'champion', mv.version)
    return {'timestamp': datetime.now(timezone.utc).isoformat(), 'v1_mae_last_30': round(m1, 6), 'v2_mae_last_30': round(m2, 6), 'relative_mae_reduction': round(red, 6), 'promotion_threshold': promotion_threshold, 'promoted': prom, 'alias_set': '@champion' if prom else None}

def run_retraining_pipeline(*, cleaned_train_df, later_df, v1_model, feature_cols, target_col='litres_per_day', date_col='date', retrain_fraction=0.70, promotion_threshold=0.10, estimator_builder=None):
    r_df, e_df = prepare_retrain_splits(cleaned_train_df, later_df, date_col=date_col, retrain_fraction=retrain_fraction)
    v2 = (estimator_builder if estimator_builder is not None else _default_estimator)()
    v2.fit(r_df[feature_cols], r_df[target_col].to_numpy(dtype='float64'))
    return promote_to_champion_if_qualified(v1_model=v1_model, v2_model=v2, eval_last_30_df=e_df, target_col=target_col, promotion_threshold=promotion_threshold)
