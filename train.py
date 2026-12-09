import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from cgrdc import (
    ID, MIN_REGION, REGION, SEED, TARGET, add_regions,
    feature_names, fit_pair, fuse_components, matrix, metrics, model, predict_pair, read_table,
)


def evaluate(frame, x, y, args):
    cities = frame[REGION].astype(str).to_numpy()
    unique_cities = sorted(set(cities))
    result = frame[[ID, REGION, TARGET]].copy()
    result["fold"] = np.int8(0)
    keys = ["P_G", "P_L", "C_r", "P_D", "P_R", "P_F"]
    for key in keys:
        result[key] = np.float32(np.nan)
    for outer, (train, valid) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(x), 1):
        print(f"Fold {outer}/5: {len(train):,} train, {len(valid):,} held out", flush=True)
        pg = predict_pair(fit_pair(x.iloc[train], y[train], SEED+outer, 100,
                                  args.jobs, args.tree_limit), x.iloc[valid])
        inner_residual = np.full(len(train), np.nan, dtype=np.float32)
        inner_cv = KFold(2, shuffle=True, random_state=SEED+10_000+outer)
        for inner, (a, b) in enumerate(inner_cv.split(train), 1):
            seed = SEED + outer*100 + inner
            p = predict_pair(fit_pair(x.iloc[train[a]], y[train[a]], seed, 51_000,
                                      args.jobs, args.tree_limit), x.iloc[train[b]])
            inner_residual[b] = y[train[b]] - p
        if not np.isfinite(inner_residual).all():
            raise RuntimeError("Inner out-of-fold residuals are incomplete.")
        pl = pg.copy()
        correction = np.zeros_like(pg)
        for i, city in enumerate(unique_cities):
            a = np.flatnonzero(cities[train] == city)
            b = np.flatnonzero(cities[valid] == city)
            if not len(b) or len(a) < args.min_region:
                continue
            city_x, test_x = x.iloc[train[a]], x.iloc[valid[b]]
            pl[b] = predict_pair(fit_pair(city_x, y[train[a]], SEED+outer+i*101, 1000,
                                         args.jobs, args.tree_limit), test_x)
            residual_model = model("residual", SEED+outer*10_000+i*100+99,
                                   args.jobs, args.tree_limit)
            correction[b] = residual_model.fit(city_x, inner_residual[a]).predict(test_x)
        pdirect, pres, fused = fuse_components(pg, pl, correction)
        result.loc[valid, "fold"] = outer
        result.loc[valid, keys] = np.column_stack((pg, pl, correction, pdirect, pres, fused))
    result.to_parquet(args.out/"oof.parquet", index=False)
    rows = [{"scope": "pooled", "model": k, **metrics(y, result[k])}
            for k in ("P_G", "P_L", "P_D", "P_R", "P_F")]
    for field in ("fold", REGION):
        for group, subset in result.groupby(field):
            rows.extend(dict(scope=field, group=group, model=k, **metrics(subset[TARGET], subset[k]))
                        for k in ("P_G", "P_L", "P_D", "P_R", "P_F"))
    pd.DataFrame(rows).to_csv(args.out/"metrics.csv", index=False)


def fit_full(frame, x, y, features, args):
    oof = read_table(args.oof, [ID, TARGET, "fold", args.oof_global_column]).sort_values(ID)
    if (not np.array_equal(frame[ID], oof[ID]) or not np.array_equal(y, oof[TARGET].astype(np.float32))
            or set(oof["fold"]) != set(range(1, 6))):
        raise ValueError("OOF IDs, RH100 labels or fold labels do not match the training table.")
    expected_folds = np.empty(len(frame), dtype=np.int8)
    for k, (_, valid) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(frame), 1):
        expected_folds[valid] = k
    if not np.array_equal(oof["fold"], expected_folds):
        raise ValueError("OOF split does not match the archived sorted-ID random-five-fold protocol.")
    residual = y - oof[args.oof_global_column].to_numpy(np.float32)
    if not np.isfinite(residual).all():
        raise ValueError("Missing or infinite global OOF predictions.")
    cities = frame[REGION].astype(str).to_numpy()
    pg = fit_pair(x, y, SEED, 100, args.jobs, args.tree_limit)
    regional = {}
    for i, city in enumerate(sorted(set(cities))):
        selected = cities == city
        if selected.sum() < args.min_region:
            continue
        city_x = x.loc[selected]
        seed = SEED+i*101
        local = fit_pair(city_x, y[selected], seed, 1000, args.jobs, args.tree_limit)
        correction = model("residual", seed+99, args.jobs, args.tree_limit).fit(city_x, residual[selected])
        regional[city] = (local, correction)
    joblib.dump(dict(features=features, global_pair=pg, regional=regional), args.out/"models.joblib")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("check", "cv", "fit"))
    cli.add_argument("--table", required=True, type=Path)
    cli.add_argument("--regions", type=Path, help="Optional separate shot_number, city_name table")
    cli.add_argument("--features", required=True, type=Path, help="JSON with an ordered features array")
    cli.add_argument("--out", type=Path, default=Path("runs/cgrdc"))
    cli.add_argument("--oof", type=Path, help="Required for fit; must contain honest global OOF predictions")
    cli.add_argument("--oof-global-column", default="P_G")
    cli.add_argument("--jobs", type=int, default=6)
    cli.add_argument("--min-region", type=int, default=MIN_REGION)
    cli.add_argument("--tree-limit", type=int, help="Smoke tests only; changes all three learner budgets")
    args = cli.parse_args()
    if args.mode == "fit" and args.oof is None:
        cli.error("fit requires --oof")
    if args.jobs < 1 or args.min_region < 1 or (args.tree_limit is not None and args.tree_limit < 1):
        cli.error("jobs, min-region and tree-limit must be positive")
    features = feature_names(args.features)
    frame = add_regions(read_table(args.table), args.regions)
    y = frame[TARGET].to_numpy(np.float32)
    x = matrix(frame, features)
    if len(frame) < 5 or not np.isfinite(y).all() or x.notna().sum().eq(0).any():
        raise ValueError("Need >=5 rows, finite RH100, and at least one valid value per predictor.")
    print(f"{len(frame):,} rows, {len(features)} predictors, "
          f"{frame[REGION].nunique()} regions, "
          f"{sum(f.startswith('ETH_CHM_') for f in features)} ETH_CHM_ predictors")
    if args.mode == "check":
        return
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "cv":
        evaluate(frame, x, y, args)
    else:
        fit_full(frame, x, y, features, args)
    report = dict(mode=args.mode, n=len(frame), predictors=features, seed=SEED,
                  min_region=args.min_region, tree_limit=args.tree_limit, jobs=args.jobs,
                  sorted_shot_sha256=hashlib.sha256(frame[ID].to_numpy("<u8").tobytes()).hexdigest())
    (args.out/"run.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
