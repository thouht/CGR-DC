import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

SEED = 42
MIN_REGION = 1000
ID, TARGET, REGION = "shot_number", "rh100", "city_name"


def model(kind, seed, jobs, tree_limit=None):
    common = dict(learning_rate=.025, random_state=seed, n_jobs=jobs)
    if kind == "xgb":
        return xgb.XGBRegressor(
            **common, n_estimators=tree_limit or 1400, max_depth=8,
            min_child_weight=2, subsample=.9, colsample_bytree=.85,
            reg_lambda=1., tree_method="hist", objective="reg:squarederror",
            eval_metric="rmse",
        )
    residual = kind == "residual"
    if not residual and kind != "lgb":
        raise ValueError(f"Unknown learner: {kind}")
    return lgb.LGBMRegressor(
        **common, n_estimators=tree_limit or (700 if residual else 2200),
        num_leaves=31 if residual else 255, max_depth=5 if residual else -1,
        min_child_samples=100 if residual else 30, subsample=.85 if residual else .9,
        subsample_freq=1, colsample_bytree=.75 if residual else .85,
        reg_lambda=10. if residual else 1., objective="regression", verbosity=-1,
    )


def feature_names(path):
    names = json.loads(path.read_text(encoding="utf-8"))["features"]
    if (not isinstance(names, list) or not names
            or not all(isinstance(f, str) and f for f in names)
            or len(set(names)) != len(names)
            or set(names).intersection({ID, TARGET, REGION, "fold", "residual", "prediction"})):
        raise ValueError("Expected a nonempty, unique list of predictor names only.")
    return names


def read_table(path, columns=None):
    if path.suffix.lower() == ".parquet":
        out = pd.read_parquet(path, columns=columns)
    elif path.suffix.lower() == ".csv":
        out = pd.read_csv(path, dtype={ID: "string"}, usecols=columns)
    else:
        raise ValueError("Use a .parquet or .csv table.")
    if ID in out:
        ids = out[ID].astype("string")
        if not ids.str.fullmatch(r"[0-9]+").fillna(False).all():
            raise ValueError("shot_number must contain exact unsigned integer IDs; no floating-point IDs.")
        out[ID] = ids.astype("uint64")
        if out[ID].duplicated().any():
            raise ValueError("Duplicate shot_number.")
    return out


def add_regions(frame, path):
    if path is not None:
        if REGION in frame:
            raise ValueError("Use either the embedded city_name or --regions, not both.")
        regions = read_table(path, [ID, REGION])
        frame = frame.merge(regions, on=ID, how="left", validate="one_to_one")
    if REGION not in frame or not frame[REGION].astype("string").str.strip().ne("").fillna(False).all():
        raise ValueError("Each row must have a city_name (embedded or from --regions).")
    return frame.sort_values(ID).reset_index(drop=True)


def matrix(frame, features):
    return frame[features].astype(np.float32).replace([np.inf, -np.inf], np.nan)


def fit_pair(x, y, seed, offset, jobs, tree_limit):
    return tuple(model(k, s, jobs, tree_limit).fit(x, y)
                 for k, s in (("xgb", seed), ("lgb", seed + offset)))


def predict_pair(models, x):
    return (models[0].predict(x).astype(np.float32)
            + models[1].predict(x).astype(np.float32)) / 2


def fuse_paths(direct, residual):
    return .5 * direct + .5 * residual


def fuse_components(global_pred, local_pred, correction):
    direct = .5 * global_pred + .5 * local_pred
    residual = global_pred + correction
    return direct, residual, fuse_paths(direct, residual)


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if not len(y) or not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError("Expected nonempty finite reference and prediction arrays.")
    error = pred - y
    sst = np.sum((y - y.mean()) ** 2)
    return dict(n=len(y), r2=float(1 - np.sum(error**2)/sst) if sst else None,
                rmse_m=float(np.sqrt(np.mean(error**2))), mae_m=float(np.mean(np.abs(error))),
                bias_m=float(np.mean(error)))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--direct", default="P_D")
    cli.add_argument("--residual", default="P_R")
    args = cli.parse_args()
    frame = read_table(args.input)
    direct = frame[args.direct].to_numpy(np.float64)
    residual = frame[args.residual].to_numpy(np.float64)
    if not (np.isfinite(direct).all() and np.isfinite(residual).all()):
        raise ValueError("Both paths must contain finite predictions.")
    fused = fuse_paths(direct, residual)
    with args.output.open("xb") as out:
        frame.assign(P_F=fused).to_parquet(out, index=False)
    if TARGET in frame:
        print(json.dumps(metrics(frame[TARGET], fused)))


if __name__ == "__main__":
    main()
