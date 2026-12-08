"""Experiments behind the modeling decisions; run through the flags of pipeline.py.

Every experiment uses the training split only and the same five patient-grouped folds, so
its rows are paired comparisons. Each writes one or more tables to reports/; the decision is
then recorded as a constant at the top of pipeline.py.

Order in which they were run: feature ablation and mutual-information selection with the
hand-set hyperparameters below, then the hyperparameter search, then the SMOTE-NC comparison
with the tuned model. The class-weight check was added afterwards and changes no decision.
"""
from functools import partial
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as SamplerPipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, mutual_info_classif
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import pipeline as pl

# Hand-set hyperparameters from before the search. The ablations use them, and the search
# reports them as its starting point, so these tables do not change when the tuned values do.
LR_START = {"C": 0.1}
XGB_START = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 1,
             "subsample": 0.8, "colsample_bytree": 0.8}

LR_GRID = {"clf__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
XGB_SPACE = {
    "clf__n_estimators": [100, 200, 300, 400, 500, 600, 800],
    "clf__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1, 0.2],
    "clf__max_depth": [2, 3, 4, 5, 6],
    "clf__min_child_weight": [1, 2, 5, 10, 20],
    "clf__subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "clf__colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
}
XGB_DRAWS = 30


def start_model(name, train, pos_weight, features, log_cols=()):
    """A model with the hand-set hyperparameters, and the input columns it uses."""
    num_cols, cat_cols = pl.get_feature_lists(train, features)
    if name == "logistic":
        return pl.make_logistic(num_cols, cat_cols, log_cols, **LR_START), num_cols + cat_cols
    return pl.make_xgboost(num_cols, cat_cols, pos_weight, **XGB_START), num_cols + cat_cols


def cv_row(label, model, X, train, base=None):
    """One table row: fold mean and SD of both scores, and the paired PR-AUC change against base."""
    y, groups = train[pl.TARGET], train[pl.GROUP]
    scores = pl.fold_scores(y, pl.get_oof_proba(model, X, y, groups), groups)
    ap = scores["pr_auc"].to_numpy()
    base = ap if base is None else base
    row = {"variant": label, "roc_auc": scores["roc_auc"].mean(), "roc_auc_sd": scores["roc_auc"].std(),
           "pr_auc": ap.mean(), "pr_auc_sd": ap.std(ddof=1),
           "pr_auc_change": (ap - base).mean(), "folds_improved": int((ap > base).sum())}
    return row, ap


def ablate_features(train, pos_weight):
    """Without the new features, with each one alone, with all three; plus log1p counts for the baseline."""
    variants = {"none": [], **{f"+ {f}": [f] for f in pl.NEW_FEATURES}, "+ all three": pl.NEW_FEATURES}
    rows = []
    for name in ("logistic", "xgboost"):
        base = None
        for variant, features in variants.items():
            model, cols = start_model(name, train, pos_weight, features)
            row, ap = cv_row(variant, model, train[cols], train, base)
            base = ap if base is None else base
            rows.append({"model": name, **row})
        if name == "logistic":      # same inputs as "none", but the three visit counts on a log scale
            model, cols = start_model(name, train, pos_weight, [], log_cols=pl.VISIT_COLS)
            row, _ = cv_row("log1p of the three visit counts", model, train[cols], train, base)
            rows.append({"model": name, **row})
    return pd.DataFrame(rows).rename(columns={"variant": "features"})


def mi_scores(X, y, n_numeric):
    """Mutual information of each encoded column with the target; one-hot columns are discrete."""
    discrete = np.arange(X.shape[1]) >= n_numeric      # numeric columns come first in the encoded matrix
    return mutual_info_classif(X, y, discrete_features=discrete, random_state=pl.RANDOM_STATE)


def ablate_mi(train, pos_weight):
    """Keep all encoded columns, the top 75% or the top 50% by mutual information, chosen inside each fold."""
    rows = []
    for name, features in pl.KEPT_FEATURES.items():
        base = None
        for label, percentile in [("all columns", None), ("top 75% by MI", 75), ("top 50% by MI", 50)]:
            model, cols = start_model(name, train, pos_weight, features)
            if percentile:
                n_numeric = len(pl.NUM_COLS) + len(features)
                select = SelectPercentile(partial(mi_scores, n_numeric=n_numeric), percentile=percentile)
                model.steps.insert(1, ("select", select))          # after encoding, before the classifier
            row, ap = cv_row(label, model, train[cols], train, base)
            base = ap if base is None else base
            rows.append({"model": name, **row})
    return pd.DataFrame(rows).rename(columns={"variant": "columns_kept"})


def search_table(search, hand_set):
    """All candidates of a search, best PR-AUC first, with the hand-set values marked."""
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(list(results["params"])).rename(columns=lambda c: c.replace("clf__", ""))
    for score in ("pr_auc", "roc_auc"):
        folds = results.filter(regex=rf"split\d+_test_{score}")
        table[score], table[f"{score}_sd"] = folds.mean(axis=1), folds.std(axis=1, ddof=1)
    table["hand_set"] = (table[list(hand_set)] == pd.Series(hand_set)).all(axis=1)
    return table.sort_values("pr_auc", ascending=False).reset_index(drop=True)


def tune(train, pos_weight):
    """Grid search for the baseline's C; random search for XGBoost. Both scored by PR-AUC.

    The hand-set values are candidates too, so the chosen values can never score below them.
    """
    y, groups = train[pl.TARGET], train[pl.GROUP]
    common = dict(scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"}, refit=False,
                  cv=pl.cv_folds(y, groups), n_jobs=pl.N_JOBS)

    model, cols = pl.final_model("logistic", train, pos_weight)
    grid = GridSearchCV(model, LR_GRID, **common).fit(train[cols], y)
    lr_table = search_table(grid, LR_START)

    model, cols = pl.final_model("xgboost", train, pos_weight)
    random = RandomizedSearchCV(model, XGB_SPACE, n_iter=XGB_DRAWS, random_state=pl.RANDOM_STATE,
                                **common).fit(train[cols], y)
    start = GridSearchCV(model, {f"clf__{k}": [v] for k, v in XGB_START.items()}, **common).fit(train[cols], y)
    xgb_table = pd.concat([search_table(random, XGB_START), search_table(start, XGB_START)]
                          ).sort_values("pr_auc", ascending=False).reset_index(drop=True)

    space, scores = [], []
    for name, table, ranges, before in [("logistic", lr_table, LR_GRID, LR_START),
                                        ("xgboost", xgb_table, XGB_SPACE, XGB_START)]:
        best, start_row = table.iloc[0], table[table["hand_set"]].iloc[0]
        for param, values in ranges.items():
            param = param.replace("clf__", "")
            space.append({"model": name, "parameter": param, "values_searched": ", ".join(map(str, values)),
                          "hand_set": before[param], "chosen": best[param]})
        for setting, row in [("hand-set", start_row), ("tuned", best)]:
            scores.append({"model": name, "setting": setting, "candidates": len(table),
                           **row[["roc_auc", "roc_auc_sd", "pr_auc", "pr_auc_sd"]].to_dict()})
    return lr_table, xgb_table, pd.DataFrame(space), pd.DataFrame(scores)


def compare_smote(train, pos_weight):
    """The final XGBoost with class weights, with SMOTE-NC instead, and with neither."""
    num_cols, cat_cols = pl.get_feature_lists(train, pl.KEPT_FEATURES["xgboost"])
    X = train[num_cols + cat_cols]
    plain = dict(eval_metric="logloss", n_jobs=1, random_state=pl.RANDOM_STATE, **pl.XGB_PARAMS)

    # SMOTE-NC needs the categorical columns unencoded, so scaling comes first and one-hot afterwards.
    scale = ColumnTransformer([("num", StandardScaler(), num_cols), ("cat", "passthrough", cat_cols)],
                              verbose_feature_names_out=False).set_output(transform="pandas")
    encode = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                              sparse_output=False), cat_cols)])
    smote = SamplerPipeline([("scale", scale),
                             ("smote", SMOTENC(categorical_features=cat_cols, random_state=pl.RANDOM_STATE)),
                             ("encode", encode),
                             ("clf", XGBClassifier(scale_pos_weight=1, **plain))])
    variants = {"class weights (final model)": pl.make_xgboost(num_cols, cat_cols, pos_weight),
                "SMOTE-NC, no class weights": smote,
                "no class weights, no resampling": pl.make_xgboost(num_cols, cat_cols, 1)}
    rows, base = [], None
    for label, model in variants.items():
        row, ap = cv_row(label, model, X, train, base)
        base = ap if base is None else base
        rows.append(row)
    return pd.DataFrame(rows).rename(columns={"variant": "imbalance_handling"})


def check_fold_weight(train, pos_weight):
    """Robustness check: does it matter that the class weight is one ratio from all training labels?

    The final XGBoost is scored twice in the same five folds: with the single ratio used everywhere
    else, and with the ratio recomputed from each fold's own training labels. The check also applies
    the recall rule to both sets of out-of-fold predictions, to see whether the threshold would move.
    Nothing is changed by this check; the final model is fitted on the whole training split, where
    the two ratios coincide.
    """
    y, groups = train[pl.TARGET], train[pl.GROUP]
    cols = pl.final_model("xgboost", train, pos_weight)[1]
    oof = {"all_labels": np.zeros(len(train)), "fold_labels": np.zeros(len(train))}
    rows = []
    for fold, (fit, val) in enumerate(pl.cv_folds(y, groups), start=1):
        own_weight = (y.iloc[fit] == 0).sum() / (y.iloc[fit] == 1).sum()
        row = {"fold": fold, "weight_all_labels": pos_weight, "weight_fold_labels": own_weight}
        for label, weight in [("all_labels", pos_weight), ("fold_labels", own_weight)]:
            model = pl.final_model("xgboost", train, weight)[0]
            model.fit(train.iloc[fit][cols], y.iloc[fit])
            proba = model.predict_proba(train.iloc[val][cols])[:, 1]
            oof[label][val] = proba
            row[f"roc_auc_{label}"] = roc_auc_score(y.iloc[val], proba)
            row[f"pr_auc_{label}"] = average_precision_score(y.iloc[val], proba)
        rows.append(row)
    table = pd.DataFrame(rows)
    for score in ("roc_auc", "pr_auc"):
        table[f"{score}_difference"] = table[f"{score}_fold_labels"] - table[f"{score}_all_labels"]
    # The decision threshold that the recall rule gives for each set of out-of-fold predictions
    # (one value per column, repeated in every row).
    for label, proba in oof.items():
        table[f"threshold_{label}"] = pl.recall_threshold(y, proba)
    table["threshold_difference"] = table["threshold_fold_labels"] - table["threshold_all_labels"]
    return table


def run(flags, train, pos_weight):
    pd.set_option("display.width", 250)
    if "--weight-check" in flags:
        table = check_fold_weight(train, pos_weight)
        table.to_csv(pl.REPORT_DIR / "pos_weight_check.csv", index=False)
        print("\nClass weight from all training labels vs from each fold's labels (final XGBoost):\n"
              + table.round(5).to_string(index=False))
        print(table.filter(regex="auc_difference").agg(["mean", "min", "max"]).round(5).to_string())
        first = table.iloc[0]
        print(f"Recall-rule threshold: {first['threshold_all_labels']:.6f} with the shared weight, "
              f"{first['threshold_fold_labels']:.6f} with fold-specific weights "
              f"(difference {first['threshold_difference']:+.6f})")
    if "--ablation" in flags:
        table = ablate_features(train, pos_weight)
        table.to_csv(pl.REPORT_DIR / "ablation_features.csv", index=False)
        print("\nFeature ablation:\n" + table.round(4).to_string(index=False))
    if "--mi" in flags:
        table = ablate_mi(train, pos_weight)
        table.to_csv(pl.REPORT_DIR / "ablation_mi.csv", index=False)
        print("\nMutual-information selection:\n" + table.round(4).to_string(index=False))
    if "--tune" in flags:
        lr_table, xgb_table, space, scores = tune(train, pos_weight)
        lr_table.to_csv(pl.REPORT_DIR / "tuning_logistic.csv", index=False)
        xgb_table.to_csv(pl.REPORT_DIR / "tuning_xgboost.csv", index=False)
        space.to_csv(pl.REPORT_DIR / "tuning_search_space.csv", index=False)
        scores.to_csv(pl.REPORT_DIR / "tuning_scores.csv", index=False)
        for title, table in [("Logistic grid", lr_table), ("XGBoost random search", xgb_table),
                             ("Search space", space), ("Before and after", scores)]:
            print(f"\n{title}:\n" + table.round(4).to_string(index=False))
    if "--smote" in flags:
        table = compare_smote(train, pos_weight)
        table.to_csv(pl.REPORT_DIR / "smote_comparison.csv", index=False)
        print("\nImbalance handling (XGBoost):\n" + table.round(4).to_string(index=False))
