"""Train and evaluate the readmission models with patient-grouped validation.

A plain run uses the training split only: cross-validation of the two final models,
out-of-fold predictions, the decision threshold, bootstrap intervals, the fairness audit and
the cost analysis. Flags run the experiments behind each decision, the interpretation step
and, once, the evaluation on the held-out patients:

    python scripts/pipeline.py --ablation | --mi | --tune | --smote    experiments.py
    python scripts/pipeline.py --weight-check                          experiments.py (robustness check)
    python scripts/pipeline.py --interpret                             interpret.py
    python scripts/pipeline.py --test                                  held-out evaluation
    python scripts/pipeline.py --save-model                            fitted final model for the app
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from evaluation import classification_metrics, cost_tables, evaluate

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
MODEL_FILE = ROOT / "models" / "final_model.joblib"
RANDOM_STATE = 42
N_JOBS = -1            # parallel worker processes for folds, searches and permutations (-1 = all cores).
                       # Use 1 on a low-memory machine: slower. XGBoost scores stay identical (it is fixed at one
                       # thread); baseline scores can differ in the 16th decimal, with the same ranking and metrics.
RECALL_TARGET = 0.60   # the threshold is the highest one whose out-of-fold recall reaches this

TARGET = "readmit_30d"
GROUP = "patient_nbr"
NOT_FEATURES = [TARGET, GROUP, "race"]   # race is kept only for the fairness audit
NUM_COLS = [
    "age", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]
NEW_FEATURES = ["n_prior_visits", "n_med_changes", "n_diag_groups"]   # built in data_prep.py
VISIT_COLS = ["number_outpatient", "number_emergency", "number_inpatient"]
BASELINE = "logistic"

# Decisions taken on the training split. Each one names the table in reports/ that backs it.
KEPT_FEATURES = {"logistic": [], "xgboost": NEW_FEATURES}   # ablation_features.csv
LOG_COLS = {"logistic": [], "xgboost": []}                  # ablation_features.csv (log1p row: not kept)
# Mutual-information selection was tested and not adopted: ablation_mi.csv.
LR_PARAMS = {"C": 0.1}                                      # tuning_logistic.csv
XGB_PARAMS = {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 5,   # tuning_xgboost.csv
              "min_child_weight": 20, "subsample": 0.9, "colsample_bytree": 0.5}


def load_clean():
    """Read the cleaned data. It has no missing values, and "None" (lab test not done) is a real level,
    so the default conversion of such strings to missing is switched off."""
    return pd.read_csv(PROCESSED_DIR / "readmission_clean.csv", low_memory=False, keep_default_na=False)


def split_train_test(df):
    """Hold out ~20% of patients as a test set; no patient appears in both parts."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(df, df[TARGET], groups=df[GROUP]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def get_feature_lists(df, new_features):
    """Numeric and categorical model inputs; new_features says which engineered columns to include."""
    cat_cols = [c for c in df.columns if c not in NUM_COLS + NEW_FEATURES + NOT_FEATURES]
    return NUM_COLS + list(new_features), cat_cols


def name_level(feature, level):
    """Name of a one-hot column, e.g. "gender=Female"; the part before "=" is the original variable."""
    return f"{feature}={level}"


def make_preprocessor(num_cols, cat_cols, log_cols=()):
    """Scaling and one-hot encoding; fit inside each CV fold, never on the whole data.

    Columns in log_cols get log(1 + x) before scaling, which compresses very skewed counts.
    """
    plain = [c for c in num_cols if c not in log_cols]
    steps = [("num", StandardScaler(), plain)]
    if log_cols:
        log_scale = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                  StandardScaler())
        steps.append(("log", log_scale, list(log_cols)))
    steps.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                       min_frequency=100,          # rare levels -> one "infrequent" column
                                       sparse_output=False,
                                       feature_name_combiner=name_level), cat_cols))
    return ColumnTransformer(steps, verbose_feature_names_out=False)


def make_logistic(num_cols, cat_cols, log_cols=(), **params):
    """Baseline: L1-regularized logistic regression with balanced class weights."""
    return Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, log_cols)),
        ("clf", LogisticRegression(l1_ratio=1, solver="liblinear", class_weight="balanced",
                                   max_iter=1000, random_state=RANDOM_STATE,
                                   **{**LR_PARAMS, **params})),
    ])


def make_xgboost(num_cols, cat_cols, pos_weight, **params):
    """Gradient-boosted trees; class imbalance handled with scale_pos_weight.

    pos_weight is one ratio (negatives per positive) computed from all training labels and reused
    in every CV fold. reports/pos_weight_check.csv compares this with fold-specific ratios.
    """
    return Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols)),
        ("clf", XGBClassifier(**{**XGB_PARAMS, **params},
                              scale_pos_weight=pos_weight, eval_metric="logloss",
                              n_jobs=1, random_state=RANDOM_STATE)),
    ])


def final_model(name, df, pos_weight):
    """The final pipeline of one model and the input columns it uses."""
    num_cols, cat_cols = get_feature_lists(df, KEPT_FEATURES[name])
    if name == "logistic":
        return make_logistic(num_cols, cat_cols, LOG_COLS[name]), num_cols + cat_cols
    return make_xgboost(num_cols, cat_cols, pos_weight), num_cols + cat_cols


def cv_folds(y, groups):
    """The five patient-grouped folds used everywhere, so all comparisons are paired."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return list(cv.split(y, y, groups))


def get_oof_proba(model, X, y, groups):
    """Out-of-fold probabilities: each row is scored by a model that never saw its patient.

    XGBoost returns 32-bit scores. They are widened to 64-bit here, so the scores in memory, the scores
    written to a file and the threshold are the same numbers and a saved score reads back exactly.
    """
    return cross_val_predict(model, X, y, cv=cv_folds(y, groups), n_jobs=N_JOBS,
                             method="predict_proba")[:, 1].astype(np.float64)


def fold_scores(y, proba, groups):
    """ROC-AUC and PR-AUC of the out-of-fold predictions, separately for each fold."""
    y = np.asarray(y)
    return pd.DataFrame([{"fold": i + 1, "roc_auc": roc_auc_score(y[val], proba[val]),
                          "pr_auc": average_precision_score(y[val], proba[val])}
                         for i, (_, val) in enumerate(cv_folds(y, groups))])


def recall_threshold(y, proba, target=RECALL_TARGET):
    """The decision rule: the highest threshold whose recall is still at least the target."""
    _, recall, thresholds = precision_recall_curve(y, proba)
    return thresholds[recall[:-1] >= target].max()


def fbeta_threshold(y, proba, beta=1):
    """Threshold that maximizes F-beta (beta > 1 favors recall); used as a sensitivity row only."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    b2 = beta ** 2
    f = (1 + b2) * precision * recall / (b2 * precision + recall + 1e-12)
    return thresholds[np.argmax(f[:-1])]   # last PR point has no threshold


def threshold_table(y, proba):
    """The chosen threshold next to the three alternatives, with what each one implies."""
    rules = {f"Recall >= {RECALL_TARGET:.2f} (chosen)": recall_threshold(y, proba), "Fixed at 0.5": 0.5,
             "Maximize F1": fbeta_threshold(y, proba), "Maximize F2": fbeta_threshold(y, proba, beta=2)}
    keep = ["recall", "precision", "f1", "fpr", "flagged"]
    rows = [{"rule": rule, "threshold": t,
             **{k: v for k, v in classification_metrics(np.asarray(y), proba, t).items() if k in keep}}
            for rule, t in rules.items()]
    return pd.DataFrame(rows)


def add_fairness_groups(df):
    """Audit groups: merge small race groups, band age midpoints into three ranges."""
    return pd.DataFrame({
        "race": df["race"].replace({"Asian": "Other", "Hispanic": "Other"}),
        "gender": df["gender"],
        "age_band": pd.cut(df["age"], bins=[0, 50, 70, 100], right=False,
                           labels=["<50", "50-69", "70+"]).astype(str),
    })


def load_decision():
    """Final model and its threshold, as saved by the last plain run."""
    scores = pd.read_csv(REPORT_DIR / "cv_scores.csv")
    final = scores.groupby("model")["pr_auc"].mean().idxmax()
    table = pd.read_csv(REPORT_DIR / "threshold_oof.csv", float_precision="round_trip")   # exact, digit for digit
    return final, table["threshold"].iloc[0]


def save_predictions(part, frame, probas, thresholds):
    """Write the scores of one set of predictions ("oof" or "test") and check that they read back unchanged.

    Every later step that applies a threshold to this file must reach the decision of the evaluation
    above, so the file is read again and the flags of each model are compared with those in memory.
    """
    frame.to_csv(PROCESSED_DIR / f"{part}_predictions.csv", index=False)
    saved = load_predictions(part)
    for name, proba in probas.items():
        same = (saved[f"{name}_proba"].to_numpy() >= thresholds[name]) == (proba >= thresholds[name])
        assert same.all(), f"{part}: {(~same).sum()} saved {name} scores fall on the other side of the threshold"


def load_predictions(part):
    """Saved scores of one set of predictions ("oof" or "test"), read back exactly as they were written."""
    return pd.read_csv(PROCESSED_DIR / f"{part}_predictions.csv", float_precision="round_trip")


def describe_params(name):
    """Hyperparameters of a final model as one line of text, for the comparison table."""
    if name == "logistic":
        return f"L1 penalty, C={LR_PARAMS['C']}, balanced class weights"
    params = ", ".join(f"{k}={v}" for k, v in XGB_PARAMS.items())
    return f"{params}, scale_pos_weight=negative/positive ratio"


def save_evaluation(part, y, patients, probas, thresholds, final, audit_groups):
    """Bootstrap intervals, fairness audit and cost tables for one set of predictions ("oof" or "test")."""
    metrics, fairness, cost = evaluate(y, patients, probas, thresholds, final, BASELINE, audit_groups)
    counts = metrics[metrics["model"] == final].set_index("metric")["estimate"]
    policies, grid = cost_tables(counts["tp"], counts["fp"], counts["fn"], counts["tn"])
    metrics.to_csv(REPORT_DIR / f"metrics_{part}.csv", index=False)
    fairness.to_csv(REPORT_DIR / f"fairness_{part}.csv", index=False)
    cost.to_csv(REPORT_DIR / f"cost_intervals_{part}.csv", index=False)
    policies.to_csv(REPORT_DIR / f"cost_policies_{part}.csv", index=False)
    grid.to_csv(REPORT_DIR / f"cost_sensitivity_{part}.csv", index=False)
    return metrics, fairness, policies


def print_evaluation(metrics, fairness, policies, final):
    shown = metrics[~metrics["metric"].isin(["tp", "fp", "fn", "tn"])]
    print(shown.round(4).to_string(index=False))
    gap_cols = ["attribute", "group", "n", "readmissions", "FNR", "FPR", "FNR_gap", "FNR_gap_low",
                "FNR_gap_high", "FNR_gap_flag", "FPR_gap", "FPR_gap_low", "FPR_gap_high", "FPR_gap_flag"]
    print(f"\nFairness audit ({final}; gaps are group minus reference, flagged when the interval excludes 0):")
    print(fairness[gap_cols].round(3).to_string(index=False))
    print("\nCost analysis per 1,000 discharges:")
    cost_cols = ["scenario", "policy", "contacted_per_1000", "prevented_per_1000", "net_benefit_per_1000"]
    print(policies[cost_cols].round(1).to_string(index=False))


def save_model(train, pos_weight):
    """Fit the final model on the whole training split and save it with what the app needs.

    Nothing is re-decided here: the model name and the threshold are read from the saved tables.
    """
    import joblib
    final, threshold = load_decision()
    model, cols = final_model(final, train, pos_weight)
    X = train[cols]
    model.fit(X, train[TARGET])
    numeric = NUM_COLS + NEW_FEATURES
    bundle = {
        "model": model, "name": final, "threshold": float(threshold), "columns": cols,
        # typical patient: median of each numeric input, most frequent level of each categorical input
        "defaults": {c: (float(X[c].median()) if c in numeric else X[c].mode().iloc[0]) for c in cols},
        "levels": {c: sorted(X[c].unique().tolist()) for c in cols if c not in numeric},
    }
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_FILE)
    print(f"Saved {final} (threshold {threshold:.3f}) to {MODEL_FILE.relative_to(ROOT)}")


def run_test(train, test, pos_weight, thresholds, final, cv):
    """Refit both final models on the training split and evaluate them once on the held-out patients."""
    probas = {}
    for name in KEPT_FEATURES:
        model, cols = final_model(name, train, pos_weight)
        probas[name] = model.fit(train[cols], train[TARGET]).predict_proba(test[cols])[:, 1].astype(np.float64)
    audit_groups = add_fairness_groups(test)
    metrics, fairness, policies = save_evaluation("test", test[TARGET], test[GROUP], probas, thresholds,
                                                  final, audit_groups)
    print_evaluation(metrics, fairness, policies, final)

    held_out = pd.DataFrame({GROUP: test[GROUP], TARGET: test[TARGET],
                             **{f"{name}_proba": p for name, p in probas.items()}}).join(audit_groups)
    save_predictions("test", held_out, probas, thresholds)

    def test_score(name, metric):      # "0.672 [0.661, 0.683]"
        row = metrics[(metrics["model"] == name) & (metrics["metric"] == metric)].iloc[0]
        return f"{row['estimate']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"

    def cv_score(name, metric):        # "0.672 ± 0.007"
        return f"{cv.loc[name, (metric, 'mean')]:.3f} ± {cv.loc[name, (metric, 'std')]:.3f}"

    comparison = pd.DataFrame([{
        "model": name + (" (final)" if name == final else " (baseline)"),
        "hyperparameters": describe_params(name),
        "cv_roc_auc": cv_score(name, "roc_auc"), "cv_pr_auc": cv_score(name, "pr_auc"),
        "test_roc_auc": test_score(name, "roc_auc"), "test_pr_auc": test_score(name, "pr_auc"),
    } for name in KEPT_FEATURES])
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison (CV: mean ± SD over folds; test: estimate [95% interval]):")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    flags = set(sys.argv[1:])
    df = load_clean()
    train, test = split_train_test(df)
    print(f"Train: {len(train):,} rows, {train[GROUP].nunique():,} patients")
    print(f"Test:  {len(test):,} rows, {test[GROUP].nunique():,} patients")
    print(f"Patients in both train and test: {len(set(train[GROUP]) & set(test[GROUP]))}")

    y, groups = train[TARGET], train[GROUP]
    pos_weight = (y == 0).sum() / (y == 1).sum()

    if flags & {"--ablation", "--mi", "--tune", "--smote", "--weight-check"}:   # experiments only
        import experiments
        experiments.run(flags, train, pos_weight)
        sys.exit()
    if "--interpret" in flags:
        import interpret
        interpret.run(train, pos_weight)
        sys.exit()
    if "--save-model" in flags:
        import pipeline      # the importable copy of this file, so the saved model can be loaded elsewhere
        pipeline.save_model(train, pos_weight)
        sys.exit()

    print("\nCross-validation of the final models (5 patient-grouped folds, training split):")
    probas, scores = {}, []
    for name in KEPT_FEATURES:
        model, cols = final_model(name, train, pos_weight)
        probas[name] = get_oof_proba(model, train[cols], y, groups)
        scores.append(fold_scores(y, probas[name], groups).assign(model=name))
    scores = pd.concat(scores, ignore_index=True)[["model", "fold", "roc_auc", "pr_auc"]]
    scores.to_csv(REPORT_DIR / "cv_scores.csv", index=False)
    cv = scores.groupby("model", sort=False)[["roc_auc", "pr_auc"]].agg(["mean", "std"])
    print(cv.round(4).to_string())

    final = cv[("pr_auc", "mean")].idxmax()      # model-lock rule: higher mean CV PR-AUC
    print(f"\nFinal model: {final} (higher mean CV PR-AUC); baseline: {BASELINE}")

    thresholds = {name: recall_threshold(y, proba) for name, proba in probas.items()}
    table = threshold_table(y, probas[final])
    table.to_csv(REPORT_DIR / "threshold_oof.csv", index=False)
    print(f"\nThreshold options for {final} (out-of-fold predictions):")
    print(table.round(3).to_string(index=False))

    print("\nOut-of-fold metrics with patient-bootstrap 95% intervals:")
    audit_groups = add_fairness_groups(train)
    results = save_evaluation("oof", y, groups, probas, thresholds, final, audit_groups)
    print_evaluation(*results, final)

    oof = pd.DataFrame({GROUP: groups, TARGET: y, **{f"{name}_proba": p for name, p in probas.items()}}
                       ).join(audit_groups)
    save_predictions("oof", oof, probas, thresholds)
    print(f"\nSaved out-of-fold predictions: {len(oof):,} rows")

    if "--test" in flags:      # the one evaluation on the held-out patients; everything above is fixed
        print("\nHeld-out test set: models refitted on the whole training split, thresholds from above.")
        run_test(train, test, pos_weight, thresholds, final, cv)
