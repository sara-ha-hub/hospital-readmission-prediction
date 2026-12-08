"""Report figures and exploratory tables.

Exploration: group sizes use all clean rows, but every readmission rate uses the training
split only, so no outcome of a held-out patient enters these tables and figures. Model figures are
drawn from the tables and predictions that pipeline.py saved; nothing is refitted here, and the
chosen threshold is never re-applied to saved scores (the threshold figure counts stays along a grid
of thresholds; the confusion matrix reads its counts from metrics_test.csv). Figures that need the
interpretation step or the test run are skipped until those have been run.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from data_prep import load_raw
from evaluation import PRACTICAL_GAP, REFERENCE
from pipeline import (NEW_FEATURES, NUM_COLS, PROCESSED_DIR, REPORT_DIR, TARGET, add_fairness_groups,
                      load_clean, load_decision, load_predictions, split_train_test)

FIG_DIR = REPORT_DIR / "figures"

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b5b5b5"   # distinct under colour blindness
INK = "#444444"                                                          # reference lines and error bars
MODEL_STYLE = {"logistic": ("Logistic regression (L1)", ORANGE, "--"),   # label, colour, line style
               "xgboost": ("XGBoost", BLUE, "-")}
ATTRIBUTE_LABELS = {"race": "Race", "gender": "Gender", "age_band": "Age"}
GROUP_LABELS = {"AfricanAmerican": "African American", "<50": "Under 50", "70+": "70 and older"}
VARIABLE_LABELS = {
    "number_inpatient": "Prior inpatient stays", "number_emergency": "Prior emergency visits",
    "number_outpatient": "Prior outpatient visits", "n_prior_visits": "Total prior visits (new)",
    "n_med_changes": "Medications changed (new)", "n_diag_groups": "Diagnosis groups (new)",
    "discharge_disposition_id": "Discharge disposition", "admission_type_id": "Admission type",
    "admission_source_id": "Admission source", "medical_specialty": "Medical specialty",
    "time_in_hospital": "Days in hospital", "num_lab_procedures": "Lab procedures",
    "num_procedures": "Procedures", "num_medications": "Medications", "number_diagnoses": "Diagnoses on record",
    "diag_1": "Primary diagnosis group", "diag_2": "Second diagnosis group", "diag_3": "Third diagnosis group",
    "age": "Age", "gender": "Gender", "A1Cresult": "HbA1c result", "max_glu_serum": "Glucose serum result",
    "diabetesMed": "Any diabetes medication", "change": "Any medication change", "insulin": "Insulin",
    "metformin": "Metformin",
}
MIN_GROUP = 500   # codes without a label below are combined into "All other codes"; groups smaller than this are not drawn
ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective",
                  5: "Not available (code 5)", 6: "Not recorded (code 6)"}
DISCHARGE = {1: "Home", 6: "Home with home health service", 3: "Skilled nursing facility",
             2: "Another short-term hospital", 22: "Rehabilitation facility",
             5: "Other inpatient institution", 4: "Intermediate care facility",
             7: "Left against medical advice", 18: "Not recorded (code 18)",
             25: "Not mapped (code 25)"}
PRIOR_VISITS = {"number_inpatient": "Prior inpatient stays",
                "number_emergency": "Prior emergency visits",
                "number_outpatient": "Prior outpatient visits"}


def rate_table(df, groups, variable):
    """Stays, readmissions and 30-day readmission rate for each level of one grouping."""
    t = df.groupby(groups.rename("group"), observed=True)[TARGET].agg(
        n="size", readmissions="sum", readmit_rate="mean").reset_index()
    t.insert(0, "variable", variable)
    return t


def readmission_rates(train):
    """Readmission rate by each variable the exploration looks at (training split only)."""
    capped = lambda col, top: train[col].clip(upper=top).astype(str).replace(str(top), f"{top}+")
    age = train["age"].map(lambda mid: f"{mid - 5}-{mid + 4}")          # midpoint 75 -> "70-79"
    visits = pd.cut(train["n_prior_visits"], [-1, 0, 1, 2, 4, np.inf],
                    labels=["0", "1", "2", "3-4", "5+"])
    parts = [
        rate_table(train, pd.Series("All training stays", index=train.index), "Overall"),
        rate_table(train, age, "Age"),
        rate_table(train, train["admission_type_id"].map(ADMISSION_TYPE).fillna("All other codes"),
                   "Admission type"),
        rate_table(train, train["discharge_disposition_id"].map(DISCHARGE).fillna("All other codes"),
                   "Discharge disposition"),
        *[rate_table(train, capped(col, 3), label) for col, label in PRIOR_VISITS.items()],
        rate_table(train, visits, "Total prior visits (new feature)"),
        rate_table(train, capped("n_med_changes", 2), "Medications changed (new feature)"),
        rate_table(train, train["n_diag_groups"].astype(str), "Diagnosis groups (new feature)"),
    ]
    return pd.concat(parts, ignore_index=True)


def demographic_table(clean, train):
    """Size of each demographic group (all clean rows) and its readmission rate (training split)."""
    def groups(df):
        return pd.DataFrame({"race": df["race"], "gender": df["gender"],
                             "age_band": add_fairness_groups(df)["age_band"]})
    all_groups, train_groups = groups(clean), groups(train)
    parts = []
    for attr in all_groups.columns:
        t = rate_table(train, train_groups[attr], attr).rename(columns={"n": "n_train"})
        n_all = all_groups[attr].value_counts()
        t.insert(2, "n_all", t["group"].map(n_all).astype(int))
        t.insert(3, "share_all", t["n_all"] / len(clean))
        parts.append(t.sort_values("n_all", ascending=False))
    table = pd.concat(parts, ignore_index=True).rename(columns={
        "variable": "attribute", "readmissions": "readmissions_train", "readmit_rate": "readmit_rate_train"})
    merged = table["group"].astype(str).replace({"Asian": "Other", "Hispanic": "Other"})
    table.insert(2, "audit_group", merged)       # small race groups are merged for the fairness audit
    return table


def missingness_table(raw):
    """Share of each raw column that is missing, plus the two lab tests that were not done."""
    missing = raw.isna().mean()
    missing = missing[missing > 0].sort_values(ascending=False)
    not_done = (raw[["max_glu_serum", "A1Cresult"]] == "None").mean()
    return pd.concat([
        pd.DataFrame({"column": missing.index, "kind": "missing", "share": missing.values}),
        pd.DataFrame({"column": not_done.index, "kind": "test not done", "share": not_done.values}),
    ], ignore_index=True)


def save_eda_tables(raw, clean, train):
    """Write the four exploratory tables; return the readmission rates for the figures."""
    missingness_table(raw).to_csv(REPORT_DIR / "eda_missingness.csv", index=False)
    summary = clean[NUM_COLS + NEW_FEATURES].describe(percentiles=[0.5, 0.95]).T   # no target used
    summary.drop(columns="count").rename_axis("feature").to_csv(REPORT_DIR / "eda_numeric_summary.csv")
    demographic_table(clean, train).to_csv(REPORT_DIR / "eda_demographics.csv", index=False)
    rates = readmission_rates(train)
    rates.to_csv(REPORT_DIR / "eda_readmission_rates.csv", index=False)
    return rates


def clean_axis(ax, value_axis):
    """Plain frame with a light grid behind the marks, on the value axis only."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=value_axis, color="#e3e3e3", lw=0.8)
    ax.set_axisbelow(True)


def plot_class_balance(rates):
    """Number of training stays with and without a readmission within 30 days."""
    row = rates[rates["variable"] == "Overall"].iloc[0]
    counts = [row["n"] - row["readmissions"], row["readmissions"]]
    labels = ["Not readmitted\nwithin 30 days", "Readmitted\nwithin 30 days"]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    bars = ax.barh(labels, counts, color=[GRAY, BLUE], height=0.6)
    ax.bar_label(bars, [f"{c:,.0f} ({c / row['n']:.1%})" for c in counts], padding=4)
    ax.set(xlabel="Hospital stays", xlim=(0, row["n"] * 1.12))
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.invert_yaxis()
    clean_axis(ax, "x")
    ax.set_title(f"Class balance in the training split (n = {row['n']:,})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_class_balance.png", dpi=200)
    plt.close(fig)


def plot_readmission_rates(rates):
    """Readmission rate by age, admission type, discharge disposition and prior visits."""
    overall = rates.loc[rates["variable"] == "Overall", "readmit_rate"].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1, 1.15]})
    percent = PercentFormatter(1, decimals=0)

    reference = dict(color="#444444", lw=1, ls="--")
    label_box = dict(facecolor="white", edgecolor="none", pad=1)     # keeps labels clear of the line

    panels = [(axes[0, 0], "Age", "Age band (years)"), (axes[0, 1], "Admission type", "Admission type"),
              (axes[1, 0], "Discharge disposition", "Discharge disposition")]
    for ax, variable, title in panels:
        g = rates[rates["variable"] == variable]
        # age keeps its natural order (youngest on top); code groups are sorted by rate
        g = g.iloc[::-1] if variable == "Age" else g[g["n"] >= MIN_GROUP].sort_values("readmit_rate")
        bars = ax.barh([f"{grp}  (n={n:,})" for grp, n in zip(g["group"], g["n"])],
                       g["readmit_rate"], color=BLUE, height=0.7)
        ax.bar_label(bars, [f"{r:.1%}" for r in g["readmit_rate"]], padding=3, fontsize=8, bbox=label_box)
        ax.axvline(overall, **reference)
        ax.text(overall, 1.0, f"All stays {overall:.1%}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8)
        ax.set(xlabel="30-day readmission rate", xlim=(0, 0.32))
        ax.set_title(title, pad=18)
        ax.xaxis.set_major_formatter(percent)
        ax.tick_params(axis="y", labelsize=8)
        clean_axis(ax, "x")

    ax = axes[1, 1]                                            # prior visits: three series, one scale
    styles = zip(PRIOR_VISITS.values(), [BLUE, ORANGE, AQUA], ["o", "s", "^"])
    for label, color, marker in styles:
        g = rates[rates["variable"] == label]
        ax.plot(g["group"], g["readmit_rate"], color=color, marker=marker, lw=2, ms=7, label=label)
        ax.annotate(f"{g['readmit_rate'].iloc[-1]:.1%}", (len(g) - 1, g["readmit_rate"].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axhline(overall, label=f"All stays ({overall:.1%})", **reference)
    ax.set(xlabel="Number of visits", ylabel="30-day readmission rate", ylim=(0, 0.32), xlim=(-0.2, 3.45))
    ax.set_title("Visits in the year before the stay", pad=18)
    ax.yaxis.set_major_formatter(percent)
    clean_axis(ax, "y")
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    fig.suptitle("30-day readmission rate by patient and stay characteristics (training split)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_readmission_rates.png", dpi=200)
    plt.close(fig)


def plot_roc_pr(predictions, part, description):
    """ROC and precision-recall curves of both models; part is "oof" or "test"."""
    y = predictions[TARGET]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, (label, color, style) in MODEL_STYLE.items():
        proba = predictions[f"{name}_proba"]
        fpr, tpr, _ = roc_curve(y, proba)
        precision, recall, _ = precision_recall_curve(y, proba)
        stable = recall >= 0.01            # below this, precision rests on a handful of stays and jumps
        ax1.plot(fpr, tpr, color=color, ls=style, lw=2,
                 label=f"{label} (ROC-AUC = {roc_auc_score(y, proba):.3f})")
        ax2.plot(recall[stable], precision[stable], color=color, ls=style, lw=2,
                 label=f"{label} (PR-AUC = {average_precision_score(y, proba):.3f})")
    ax1.plot([0, 1], [0, 1], color=INK, lw=1, ls=":", label="Chance")
    ax2.axhline(y.mean(), color=INK, lw=1, ls=":", label=f"Base rate ({y.mean():.3f})")
    ax1.set(xlabel="False positive rate", ylabel="Recall (true positive rate)", title="ROC curve")
    ax2.set(xlabel="Recall (shown from 0.01)", ylabel="Precision", title="Precision-recall curve",
            ylim=(0, 0.7))
    ax1.legend(loc="lower right", frameon=False)
    ax2.legend(loc="upper right", frameon=False)
    for ax in (ax1, ax2):
        clean_axis(ax, "both")
    fig.suptitle(description)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{part}_roc_pr.png", dpi=200)
    plt.close(fig)


def plot_threshold_tradeoff(oof, final):
    """Recall, precision and share flagged across thresholds, with the chosen rule and the alternatives."""
    y, p = oof[TARGET].to_numpy(), oof[f"{final}_proba"].to_numpy()
    ts = np.linspace(0.2, 0.8, 121)   # outside this range almost nobody / everybody is flagged
    flagged = np.array([(p >= t).sum() for t in ts])
    hits = np.array([((p >= t) & (y == 1)).sum() for t in ts])
    lines = {"Recall": (hits / (y == 1).sum(), BLUE, "-"),
             "Precision": (hits / np.maximum(flagged, 1), ORANGE, "--"),
             "Share of stays flagged": (flagged / len(p), AQUA, "-.")}

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for label, (values, color, style) in lines.items():
        ax.plot(ts, values, color=color, ls=style, lw=2, label=label)
    rules = pd.read_csv(REPORT_DIR / "threshold_oof.csv").sort_values("threshold").reset_index(drop=True)
    for i, row in rules.iterrows():                      # labels cycle through three heights so they do not collide
        chosen = "chosen" in row["rule"]
        ax.axvline(row["threshold"], color=INK, lw=1.6 if chosen else 0.9, ls="-" if chosen else ":")
        ax.text(row["threshold"], 1.02 + 0.07 * (i % 3), f"{row['rule']}: {row['threshold']:.3f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold" if chosen else "normal")
    ax.set(xlabel="Decision threshold", ylabel="Rate", ylim=(0, 1), xlim=(0.2, 0.8))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    clean_axis(ax, "y")
    ax.legend(loc="upper right", frameon=False)
    ax.set_title(f"{MODEL_STYLE[final][0]}: threshold trade-off (out-of-fold predictions)", pad=58)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "oof_threshold_tradeoff.png", dpi=200)
    plt.close(fig)


def plot_fairness_rates(final, threshold):
    """FNR and FPR of each audit group with 95% intervals (out-of-fold predictions)."""
    table = pd.read_csv(REPORT_DIR / "fairness_oof.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True, gridspec_kw={"width_ratios": [4, 2, 3]})
    for ax, (attr, g) in zip(axes, table.groupby("attribute", sort=False)):
        x, width = np.arange(len(g)), 0.38
        for offset, rate, color, label in [(-width / 2, "FNR", BLUE, "FNR (missed readmissions)"),
                                           (width / 2, "FPR", ORANGE, "FPR (false alarms)")]:
            errors = [g[rate] - g[f"{rate}_low"], g[f"{rate}_high"] - g[rate]]
            ax.bar(x + offset, g[rate], width - 0.03, color=color, label=label,
                   yerr=errors, error_kw=dict(ecolor=INK, lw=1, capsize=2))
        ax.set_xticks(x, [f"{GROUP_LABELS.get(grp, grp)}\n(n={n:,})" for grp, n in zip(g["group"], g["n"])],
                      fontsize=8)
        ax.set_title(ATTRIBUTE_LABELS[attr])
        clean_axis(ax, "y")
    axes[0].set(ylabel="Rate", ylim=(0, 0.75))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle(f"{MODEL_STYLE[final][0]} error rates by group "
                 f"(out-of-fold, threshold = {threshold:.3f}, bars show 95% intervals)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fairness_fnr_fpr.png", dpi=200)
    plt.close(fig)


def plot_fairness_gaps():
    """Signed gap of every group to its reference group, for both audits, with 95% intervals."""
    audits = {"test": ("Test set (primary audit)", BLUE, "o"),
              "oof": ("Out-of-fold, training split (secondary audit)", ORANGE, "s")}
    audits = {part: style for part, style in audits.items() if (REPORT_DIR / f"fairness_{part}.csv").exists()}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, rate, title in [(axes[0], "FNR", "Gap in FNR (missed readmissions)"),
                            (axes[1], "FPR", "Gap in FPR (false alarms)")]:
        for i, (part, (label, color, marker)) in enumerate(audits.items()):
            g = pd.read_csv(REPORT_DIR / f"fairness_{part}.csv").query("not reference").iloc[::-1]
            names = [f"{GROUP_LABELS.get(grp, grp)} vs {GROUP_LABELS.get(REFERENCE[attr], REFERENCE[attr])}"
                     for attr, grp in zip(g["attribute"], g["group"])]
            shift = 0 if len(audits) == 1 else (0.16 if i == 0 else -0.16)   # two audits sit side by side
            ypos = np.arange(len(g)) + shift
            gap = g[f"{rate}_gap"]
            ax.errorbar(gap, ypos, xerr=[gap - g[f"{rate}_gap_low"], g[f"{rate}_gap_high"] - gap],
                        fmt="none", ecolor=color, lw=1.6, capsize=3)
            flagged = g[f"{rate}_gap_flag"].to_numpy()        # filled marker = interval excludes zero
            ax.scatter(gap[flagged], ypos[flagged], color=color, marker=marker, s=46, zorder=3, label=label)
            ax.scatter(gap[~flagged], ypos[~flagged], facecolor="white", edgecolor=color, marker=marker,
                       s=46, zorder=3, linewidth=1.6)
            ax.set_yticks(np.arange(len(g)), names, fontsize=8)
        ax.axvline(0, color=INK, lw=1)
        for edge in (-PRACTICAL_GAP, PRACTICAL_GAP):
            ax.axvline(edge, color=INK, lw=0.9, ls="--")
        ax.set(title=title, xlabel="Group rate minus reference-group rate", xlim=(-0.3, 0.4))
        clean_axis(ax, "x")
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Fairness gaps with 95% intervals. Filled marker: interval excludes zero. "
                 "Dashed lines: ±0.10.", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_DIR / "fairness_gaps.png", dpi=200)
    plt.close(fig)


def plot_shap_importance(top=15):
    """Mean absolute SHAP value of the strongest variables; dots show the five fold models."""
    table = pd.read_csv(REPORT_DIR / "shap_importance.csv").head(top).iloc[::-1]
    folds = table.filter(like="fold_")                      # one column per fold model
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ypos = np.arange(len(table))
    ax.barh(ypos, table["mean"], color=BLUE, height=0.7, label="Mean over the five folds")
    for i, column in enumerate(folds):
        ax.scatter(folds[column], ypos, color=INK, s=12, zorder=3, label="One fold" if i == 0 else None)
    ax.set_yticks(ypos, [VARIABLE_LABELS.get(v, v) for v in table["variable"]], fontsize=9)
    ax.set(xlabel="Mean |SHAP value| (log-odds)", title="XGBoost: what drives the predicted risk")
    clean_axis(ax, "x")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shap_importance.png", dpi=200)
    plt.close(fig)


def plot_confusion_matrix(final, threshold):
    """Counts on the test set at the chosen threshold, with the share of each actual class."""
    counts = pd.read_csv(REPORT_DIR / "metrics_test.csv").query("model == @final").set_index("metric")["estimate"]
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,.0f}\n({shares[i, j]:.1%} of row)", ha="center", va="center",
                    color="white" if shares[i, j] > 0.55 else "black")
    ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
    ax.set_yticks([0, 1], ["Not readmitted", "Readmitted\nwithin 30 days"])
    ax.set(xlabel="Model decision", ylabel="Actual outcome")
    ax.set_title(f"{MODEL_STYLE[final][0]} on the test set (threshold = {threshold:.3f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_confusion_matrix.png", dpi=200)
    plt.close(fig)


def plot_cost_policies():
    """Net benefit per 1,000 discharges of three contact policies under three sets of assumptions."""
    table = pd.read_csv(REPORT_DIR / "cost_policies_test.csv")
    short = {"Model at the chosen threshold": "Model,\nflagged discharges",      # the unit is a discharge:
             "Same number of random patients": "Random discharges,\nsame number",  # a patient with two stays
             "Every patient": "Every\ndischarge"}                                 # counts twice
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for ax, (scenario, g) in zip(axes, table.groupby("scenario", sort=False)):
        values = g["net_benefit_per_1000"] / 1000
        colors = [BLUE if "Model" in policy else GRAY for policy in g["policy"]]
        bars = ax.bar([short[policy] for policy in g["policy"]], values, color=colors, width=0.65)
        ax.bar_label(bars, [f"{v:,.0f}" for v in values], padding=3, fontsize=9)
        ax.axhline(0, color=INK, lw=1)
        row = g.iloc[0]
        ax.set_title(f"{scenario.capitalize()}\nreadmission \\${row['readmission_cost']:,.0f}, "    # \$ = plain dollar sign
                     f"effect {row['effect']:.0%}, contact \\${row['contact_cost']:,.0f}", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        clean_axis(ax, "y")
    axes[0].set_ylabel("Net benefit per 1,000 discharges (thousand dollars)")
    axes[0].margins(y=0.15)
    fig.suptitle("Cost analysis on the test set: estimated net benefit versus usual care without the bundle")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cost_policies.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    clean = load_clean()
    train, _ = split_train_test(clean)        # the held-out part is not used for anything here
    rates = save_eda_tables(load_raw(), clean, train)
    plot_class_balance(rates)
    plot_readmission_rates(rates)

    final, threshold = load_decision()
    oof = load_predictions("oof")
    plot_roc_pr(oof, "oof", "Out-of-fold predictions, 5-fold patient-grouped CV on the training split")
    plot_threshold_tradeoff(oof, final)
    plot_fairness_rates(final, threshold)
    plot_fairness_gaps()
    if (REPORT_DIR / "shap_importance.csv").exists():        # written by pipeline.py --interpret
        plot_shap_importance()
    if (REPORT_DIR / "metrics_test.csv").exists():           # written by pipeline.py --test
        plot_confusion_matrix(final, threshold)
        plot_cost_policies()
    if (PROCESSED_DIR / "test_predictions.csv").exists():
        plot_roc_pr(load_predictions("test"), "test", "Held-out test set (20% of patients, one final evaluation)")
    print(f"Saved exploratory tables to {REPORT_DIR} and figures to {FIG_DIR}")


