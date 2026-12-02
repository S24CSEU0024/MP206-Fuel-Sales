import json, logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error
# Configure a JSON-formatted logger once and avoid duplicate handlers on repeated calls.
def get_prediction_logger(logger_name='fuel_ml.predictions', log_file=None):
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter('%(message)s')
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(p, encoding='utf-8')
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger

def log_prediction_request(logger, *, model_version, features, prediction, request_id=None, latency_ms=None):
    payload = {'timestamp': datetime.now(timezone.utc).isoformat(), 'request_id': request_id, 'model_version': model_version, 'zone': features.get('zone'), 'latency_ms': round(latency_ms, 3) if latency_ms is not None else None, 'features': features, 'prediction_litres_per_day': float(prediction)}
    logger.info(json.dumps(payload, default=str))
    return payload

def calculate_psi(expected, actual, bins=10, eps=1e-6):
    exp_arr = pd.Series(expected).dropna().to_numpy(dtype='float64')
    act_arr = pd.Series(actual).dropna().to_numpy(dtype='float64')
    if exp_arr.size == 0 or act_arr.size == 0:
        return 0.0
    edges = np.unique(np.percentile(exp_arr, np.linspace(0, 100, bins + 1)))
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)
    exp_props = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, None)
    act_props = np.clip(act_counts / max(act_counts.sum(), 1), eps, None)
    return float(np.sum((act_props - exp_props) * np.log(act_props / exp_props)))

def evaluate_numeric_drift(train_clean_df, later_df, bins=10):
    cols = [c for c in train_clean_df.select_dtypes(include=[np.number]).columns if c in later_df.columns]
    rows = [{'column': c, 'psi': round(calculate_psi(train_clean_df[c], later_df[c], bins=bins), 6)} for c in cols]
    df_out = pd.DataFrame(rows)
    return df_out.sort_values('psi', ascending=False).reset_index(drop=True) if not df_out.empty else df_out

def evaluate_v1_by_zone(v1_model, later_df, target_col='litres_per_day', zone_col='zone'):
    rows = []
    for z_val, grp in later_df.groupby(zone_col, dropna=False):
        y_true = grp[target_col].to_numpy(dtype='float64')
        y_pred = np.asarray(v1_model.predict(grp), dtype='float64')
        rows.append({zone_col: z_val, 'rows': int(len(grp)), 'v1_mae': round(float(mean_absolute_error(y_true, y_pred)), 6)})
    zone_df = pd.DataFrame(rows).sort_values('v1_mae', ascending=False).reset_index(drop=True)
    worst = zone_df.iloc[0].to_dict()
    return zone_df, {'worst_zone': worst[zone_col], 'v1_mae': worst['v1_mae'], 'rows': worst['rows']}
