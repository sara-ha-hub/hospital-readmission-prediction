"""Evaluation helpers: metrics, patient-level bootstrap, fairness gaps and cost analysis.

Nothing here fits a model. Every function works on labels, predicted scores and group
labels, so the same code serves the out-of-fold predictions and the held-out test set.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

N_RESAMPLES = 2000
SEED = 42
REFERENCE = {"race": "Caucasian", "gender": "Male", "age_band": "<50"}   # gaps are measured against these
PRACTICAL_GAP = 0.10       # size the proposal calls practically relevant; shown, not used as the test

# Cost assumptions as (low, base, high); fixed in note/stage7_cost_assumptions.md before the test run.
READMISSION_COST = (15_200, 18_000, 19_900)   # hospital cost of one readmission, dollars
EFFECT = (0.09, 0.18, 0.27)                   # relative reduction in readmissions among contacted patients
CONTACT_COST = (104, 150, 200)                # cost of the follow-up bundle per contacted patient, dollars
SCENARIOS = {"pessimistic": (0, 0, 2), "base": (1, 1, 1), "optimistic": (2, 2, 0)}   # index into C, e, c


def classification_metrics(y, proba, threshold, w=None):
    """Ranking and threshold metrics. w[i] is how many times row i counts (1 without resampling)."""
    w = np.ones(len(y)) if w is None else w
    pred = proba >= threshold
    tp, fp = w[pred & (y == 1)].sum(), w[pred & (y == 0)].sum()
    fn, tn = w[~pred & (y == 1)].sum(), w[~pred & (y == 0)].sum()
    order = np.argsort(-proba, kind="stable")
    top = order[np.cumsum(w[order]) <= 0.10 * w.sum()]            # the 10% of stays with the highest score
    top_rate = (w[top] * y[top]).sum() / w[top].sum()
    return {
        "roc_auc": roc_auc_score(y, proba, sample_weight=w),
        "pr_auc": average_precision_score(y, proba, sample_weight=w),
        "recall": tp / (tp + fn), "precision": tp / (tp + fp),
        "f1": 2 * tp / (2 * tp + fp + fn), "fpr": fp / (fp + tn),
        "flagged": (tp + fp) / w.sum(),
        "top_decile_lift": top_rate / ((tp + fn) / w.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def fairness_statistic(y, pred, groups_df):
    """Return a function of w that gives FNR and FPR per group and their signed gaps to the reference."""
    coded = {attr: pd.factorize(groups_df[attr].astype(str), sort=True) for attr in groups_df.columns}
    missed, false_alarm = (y == 1) & ~pred, (y == 0) & pred

    def rates(w):
        out = {}
        for attr, (codes, levels) in coded.items():
            total = lambda mask: np.bincount(codes, weights=w * mask, minlength=len(levels))
            fnr, fpr = total(missed) / total(y == 1), total(false_alarm) / total(y == 0)
            ref = list(levels).index(REFERENCE[attr])
            for i, level in enumerate(levels):
                out[f"fairness|{attr}|{level}|FNR"] = fnr[i]
                out[f"fairness|{attr}|{level}|FPR"] = fpr[i]
                if i != ref:
                    out[f"fairness|{attr}|{level}|FNR_gap"] = fnr[i] - fnr[ref]
                    out[f"fairness|{attr}|{level}|FPR_gap"] = fpr[i] - fpr[ref]
        return out
    return rates


def patient_bootstrap(groups, statistic, n_resamples=N_RESAMPLES, seed=SEED):
    """Point estimates and percentile 95% intervals from resampling patients, not stays.

    statistic(w) returns a dict of numbers, where w[i] is how often row i's patient was drawn.
    Every number is computed on the same resamples, so differences between them are paired.
    """
    codes = pd.factorize(groups)[0]
    n_patients = codes.max() + 1
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame([
        statistic(np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients)[codes].astype(float))
        for _ in range(n_resamples)])
    return pd.DataFrame({"estimate": pd.Series(statistic(np.ones(len(codes)))),
                         "ci_low": draws.quantile(0.025), "ci_high": draws.quantile(0.975)})


def net_benefit(prevented_from, contacted, effect, readmission_cost, contact_cost):
    """Dollars saved by prevented readmissions minus the cost of contacting patients."""
    return prevented_from * effect * readmission_cost - contacted * contact_cost


def policy_counts(tp, fp, fn, tn):
    """Per 1,000 discharges: readmissions among contacted patients and patients contacted, per policy."""
    n = tp + fp + fn + tn
    flagged, readmitted = (tp + fp) / n * 1000, (tp + fn) / n * 1000
    return {"Model at the chosen threshold": (tp / n * 1000, flagged),
            "Same number of random patients": (flagged * readmitted / 1000, flagged),
            "Every patient": (readmitted, 1000.0)}


def cost_tables(tp, fp, fn, tn):
    """Policy comparison under three scenarios, and the full sensitivity grid for the model."""
    policies = policy_counts(tp, fp, fn, tn)
    rows = []
    for scenario, (i_cost, i_effect, i_contact) in SCENARIOS.items():
        cost, effect, contact = READMISSION_COST[i_cost], EFFECT[i_effect], CONTACT_COST[i_contact]
        for policy, (readmissions, contacted) in policies.items():
            precision = readmissions / contacted
            rows.append({
                "scenario": scenario, "readmission_cost": cost, "effect": effect, "contact_cost": contact,
                "policy": policy, "contacted_per_1000": contacted,
                "prevented_per_1000": readmissions * effect,
                "prevented_per_contact": precision * effect,
                "net_benefit_per_1000": net_benefit(readmissions, contacted, effect, cost, contact),
                "breakeven_effect": contact / (precision * cost),
                "breakeven_contact_cost": precision * effect * cost,
                "breakeven_readmission_cost": contact / (precision * effect)})
    grid = [{"readmission_cost": cost, "effect": effect, "contact_cost": contact,
             **{policy: net_benefit(readmissions, contacted, effect, cost, contact)
                for policy, (readmissions, contacted) in policies.items()}}
            for cost in READMISSION_COST for effect in EFFECT for contact in CONTACT_COST]
    return pd.DataFrame(rows), pd.DataFrame(grid)


def cost_statistic(metrics):
    """Base-case net benefit per 1,000 discharges, and the gain over random contact, from one metrics dict."""
    policies = policy_counts(metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"])
    base = (EFFECT[1], READMISSION_COST[1], CONTACT_COST[1])
    value = {policy: net_benefit(*counts, *base) for policy, counts in policies.items()}
    model = value["Model at the chosen threshold"]
    return {"cost|net_benefit_per_1000": model,
            "cost|gain_over_random_per_1000": model - value["Same number of random patients"],
            "cost|gain_over_everyone_per_1000": model - value["Every patient"]}


def evaluate(y, patients, probas, thresholds, final, baseline, audit_groups):
    """All statistics with patient-bootstrap intervals, split into three tidy tables.

    probas maps a model name to its scores and thresholds to its decision threshold. The
    fairness audit and the cost analysis use the final model only.
    """
    y = np.asarray(y)
    fairness = fairness_statistic(y, probas[final] >= thresholds[final], audit_groups)

    def statistic(w):
        out = {}
        for name, proba in probas.items():
            for metric, value in classification_metrics(y, proba, thresholds[name], w).items():
                out[f"{name}|{metric}"] = value
        for metric in ("roc_auc", "pr_auc"):
            out[f"{final} minus {baseline}|{metric}"] = out[f"{final}|{metric}"] - out[f"{baseline}|{metric}"]
        out.update(fairness(w))
        out.update(cost_statistic({m: out[f"{final}|{m}"] for m in ("tp", "fp", "fn", "tn")}))
        return out

    summary = patient_bootstrap(patients, statistic)
    is_fair, is_cost = summary.index.str.startswith("fairness|"), summary.index.str.startswith("cost|")

    metrics = summary[~is_fair & ~is_cost].copy()
    metrics.insert(0, "metric", metrics.index.str.split("|").str[1])
    metrics.insert(0, "model", metrics.index.str.split("|").str[0])
    cost = summary[is_cost].rename_axis("quantity").reset_index()
    cost["quantity"] = cost["quantity"].str.split("|").str[1]
    return metrics.reset_index(drop=True), fairness_table(summary[is_fair], y, audit_groups), cost


def fairness_table(summary, y, audit_groups):
    """One row per group: size, error rates and signed gaps to the reference group, with intervals."""
    parts = summary.index.str.split("|")
    long = summary.assign(attribute=parts.str[1], group=parts.str[2], quantity=parts.str[3])
    wide = long.pivot(index=["attribute", "group"], columns="quantity", values=["estimate", "ci_low", "ci_high"])
    rows = []
    for (attr, group), values in wide.iterrows():
        mask = (audit_groups[attr].astype(str) == group).to_numpy()
        row = {"attribute": attr, "group": group, "reference": group == REFERENCE[attr],
               "n": int(mask.sum()), "readmissions": int(y[mask].sum())}
        for quantity in ("FNR", "FPR", "FNR_gap", "FPR_gap"):
            row[quantity] = values[("estimate", quantity)]
            row[f"{quantity}_low"], row[f"{quantity}_high"] = values[("ci_low", quantity)], values[("ci_high", quantity)]
        for rate in ("FNR", "FPR"):                       # flag only when the interval excludes zero
            low, high = row[f"{rate}_gap_low"], row[f"{rate}_gap_high"]
            row[f"{rate}_gap_flag"] = bool(low > 0 or high < 0)
            row[f"{rate}_gap_above_0.10"] = bool(abs(row[f"{rate}_gap"]) > PRACTICAL_GAP)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["position"] = table["attribute"].map({attr: i for i, attr in enumerate(REFERENCE)})
    table = table.sort_values(["position", "reference", "group"], ascending=[True, False, True])
    return table.drop(columns="position").reset_index(drop=True)      # reference group first
