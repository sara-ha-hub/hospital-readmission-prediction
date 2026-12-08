"""Interpretation of the final models on training folds only; run with pipeline.py --interpret.

For each of the five folds the models are fitted on the other four folds and explained on the
fold left out. Every number therefore describes patients the model did not see, and the
spread across folds shows how stable each driver is. The error analysis reads the
out-of-fold predictions and the threshold saved by a plain pipeline run.
"""
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
import pipeline as pl

TOP = 10      # a driver is called stable when it is in the top 10 of all five folds


def fold_table(per_fold):
    """Variables by folds, with the mean, the share of the total and the number of folds in the top 10."""
    table = pd.DataFrame(per_fold).T.rename(columns=lambda i: f"fold_{i + 1}")
    in_top = (table.rank(ascending=False) <= TOP).sum(axis=1)
    table.insert(0, "mean", table.mean(axis=1))
    table.insert(1, "share", table["mean"] / table["mean"].sum())
    table.insert(2, f"folds_in_top_{TOP}", in_top)
    return table.sort_values("mean", ascending=False).rename_axis("variable").reset_index()


def shap_by_variable(model, X):
    """SHAP values (log-odds) per stay, with one-hot columns summed back to their original variable."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    values = shap.TreeExplainer(clf).shap_values(prep.transform(X))
    variables = [name.split("=")[0] for name in prep.get_feature_names_out()]
    return pd.DataFrame(values, index=X.index).T.groupby(variables).sum().T


def coefficients(model):
    """Coefficient of every encoded column; numeric inputs are per one standard deviation."""
    return pd.Series(model.named_steps["clf"].coef_[0], index=model.named_steps["prep"].get_feature_names_out())


def explain_folds(train, pos_weight):
    """Fit both models on each fold's training part and explain them on its validation part.

    Both get permutation importance; the baseline also gives its coefficients and XGBoost its SHAP values.
    """
    y, groups = train[pl.TARGET], train[pl.GROUP]
    shap_parts, shap_folds, coef_folds, perm_folds = [], [], [], {name: [] for name in pl.KEPT_FEATURES}
    for fold, (fit_idx, val_idx) in enumerate(pl.cv_folds(y, groups)):
        for name in pl.KEPT_FEATURES:
            model, cols = pl.final_model(name, train, pos_weight)
            model.fit(train.iloc[fit_idx][cols], y.iloc[fit_idx])
            X_val, y_val = train.iloc[val_idx][cols], y.iloc[val_idx]
            perm = permutation_importance(model, X_val, y_val, scoring="average_precision",
                                          n_repeats=5, random_state=pl.RANDOM_STATE, n_jobs=pl.N_JOBS)
            perm_folds[name].append(pd.Series(perm.importances_mean, index=cols))
            if name == "logistic":
                coef_folds.append(coefficients(model))
            else:
                values = shap_by_variable(model, X_val)
                shap_parts.append(values)
                shap_folds.append(values.abs().mean())
        print(f"  fold {fold + 1} explained")
    return pd.concat(shap_parts).sort_index(), shap_folds, coef_folds, perm_folds


def coefficient_table(coef_folds):
    """Baseline coefficients across the five fold models: mean, range and how often each is non-zero.

    Every level of a categorical input has its own coefficient (no reference level is dropped), the
    model is L1-penalized and class-weighted, so exp_coef is not an odds ratio against a reference
    group. A contrast between two levels is exp(coefficient A - coefficient B).
    """
    coefs = pd.DataFrame(coef_folds).T      # a level that is rare in one fold is missing there
    table = pd.DataFrame({"mean_coef": coefs.mean(axis=1), "min_coef": coefs.min(axis=1),
                          "max_coef": coefs.max(axis=1), "exp_coef": np.exp(coefs.mean(axis=1)),
                          "folds_nonzero": (coefs.fillna(0) != 0).sum(axis=1),
                          "same_sign_in_all_folds": (np.sign(coefs).nunique(axis=1) == 1)
                                                    & (coefs.fillna(0) != 0).all(axis=1)})
    order = table["mean_coef"].abs().sort_values(ascending=False).index
    return table.loc[order].rename_axis("encoded_column").reset_index()


def age_table(shap_values, train):
    """Mean SHAP contribution of age and of all other inputs, by age band (log-odds).

    SHAP values are measured from each fold model's expected value, which is not added back, so
    "total" is the mean fold-centered margin of the band, not the raw margin.
    """
    bands = pl.add_fairness_groups(train)["age_band"]
    parts = pd.DataFrame({"age": shap_values["age"], "all_other_inputs": shap_values.drop(columns="age").sum(axis=1)})
    table = parts.groupby(bands).mean().assign(n=bands.value_counts()).loc[["<50", "50-69", "70+"]]
    table["total"] = table["age"] + table["all_other_inputs"]
    return table.rename_axis("age_band").reset_index()[["age_band", "n", "age", "all_other_inputs", "total"]]


def error_analysis(train, final, threshold):
    """Profile of the four outcome groups at the threshold, and of false alarms among patients aged 70+.

    The groups must be those of the main evaluation, so their sizes are checked against metrics_oof.csv.
    """
    oof = pl.load_predictions("oof")
    flagged, actual = oof[f"{final}_proba"] >= threshold, oof[pl.TARGET] == 1
    outcome = np.select([flagged & actual, ~flagged & actual, flagged & ~actual], ["TP", "FN", "FP"], "TN")
    evaluated = pd.read_csv(pl.REPORT_DIR / "metrics_oof.csv").query("model == @final").set_index("metric")["estimate"]
    counts = pd.Series(outcome).value_counts()
    for group in ["TP", "FN", "FP", "TN"]:
        assert counts[group] == evaluated[group.lower()], \
            f"error profile has {counts[group]:,} {group}, the evaluation has {evaluated[group.lower()]:,.0f}"
    older = (train["age"] >= 70).to_numpy()
    profile = pd.DataFrame({
        "Stays": 1.0,
        "Mean predicted score": oof[f"{final}_proba"],
        "Mean age (band midpoint)": train["age"],
        "Mean days in hospital": train["time_in_hospital"],
        "Mean number of medications": train["num_medications"],
        "Mean number of diagnoses": train["number_diagnoses"],
        "Mean prior inpatient stays": train["number_inpatient"],
        "Mean prior emergency visits": train["number_emergency"],
        "Mean prior outpatient visits": train["number_outpatient"],
        "Share with no prior inpatient stay": train["number_inpatient"] == 0,
        "Share discharged home": train["discharge_disposition_id"] == 1,
        "Share discharged to a skilled nursing facility": train["discharge_disposition_id"] == 3,
        "Share admitted as emergency": train["admission_type_id"] == 1,
        "Share on insulin": train["insulin"] != "No",
        "Share with HbA1c measured": train["A1Cresult"] != "None",
        "Share with a circulatory primary diagnosis": train["diag_1"] == "Circulatory",
    }).astype(float)
    table = profile.groupby(outcome).mean().T[["TP", "FN", "FP", "TN"]]
    old = profile[older].groupby(outcome[older]).mean().T
    table["FP_age_70plus"], table["TN_age_70plus"] = old["FP"], old["TN"]
    table.loc["Stays"] = [*pd.Series(outcome).value_counts()[["TP", "FN", "FP", "TN"]],
                          *pd.Series(outcome[older]).value_counts()[["FP", "TN"]]]
    return table.rename_axis("characteristic").reset_index()


def run(train, pos_weight):
    pd.set_option("display.width", 250)
    final, threshold = pl.load_decision()
    print("\nExplaining both models on the five training folds:")
    shap_values, shap_folds, coef_folds, perm_folds = explain_folds(train, pos_weight)

    tables = {
        "shap_importance": fold_table(shap_folds),          # mean |SHAP| per original variable
        "shap_age": age_table(shap_values, train),
        "lr_coefficients": coefficient_table(coef_folds),
        "permutation_importance": pd.concat(
            [fold_table(folds).assign(model=name) for name, folds in perm_folds.items()], ignore_index=True),
        "error_analysis": error_analysis(train, final, threshold),
    }
    for name, table in tables.items():
        table.to_csv(pl.REPORT_DIR / f"{name}.csv", index=False)
        print(f"\n{name}:\n" + table.head(15).round(4).to_string(index=False))
