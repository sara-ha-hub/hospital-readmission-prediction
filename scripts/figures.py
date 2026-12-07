"""Report figures and exploratory tables.

Exploration: group sizes use all clean rows, but every readmission rate uses the training
split only, so the held-out patients stay unseen. Model figures are built from the saved
out-of-fold predictions.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from data_prep import load_raw
from pipeline import (NEW_FEATURES, NUM_COLS, PROCESSED_DIR, ROOT, TARGET, THRESHOLD,
                      add_fairness_groups, load_clean, split_train_test, tune_threshold)

REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
MODELS = {"Logistic (L1)": "lr_proba", "XGBoost": "xgb_proba"}

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b5b5b5"   # distinct under colour blindness
MIN_GROUP = 500   # smaller code groups are pooled into "All other codes"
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


def plot_roc_pr(oof):
    """ROC and precision-recall curves for both models."""
    y = oof[TARGET]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for label, col in MODELS.items():
        fpr, tpr, _ = roc_curve(y, oof[col])
        ax1.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc_score(y, oof[col]):.3f})")
        precision, recall, _ = precision_recall_curve(y, oof[col])
        ax2.plot(recall, precision, label=f"{label} (AP = {average_precision_score(y, oof[col]):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax2.axhline(y.mean(), color="k", ls="--", lw=1, label=f"Base rate ({y.mean():.3f})")
    ax1.set(xlabel="False positive rate", ylabel="Recall (true positive rate)", title="ROC curve")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    ax1.legend(loc="lower right")
    ax2.legend(loc="upper right")
    fig.suptitle("Out-of-fold predictions, 5-fold patient-grouped CV on the training set")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "oof_roc_pr.png", dpi=200)
    plt.close(fig)


def plot_threshold_tradeoff(oof):
    """Recall, precision and share flagged across thresholds for XGBoost."""
    y, p = oof[TARGET].to_numpy(), oof["xgb_proba"].to_numpy()
    ts = np.linspace(0.2, 0.8, 121)   # outside this range almost nobody / everybody is flagged
    flagged = np.array([(p >= t).sum() for t in ts])
    hits = np.array([((p >= t) & (y == 1)).sum() for t in ts])
    recall = hits / (y == 1).sum()
    precision = np.divide(hits, flagged, out=np.full(len(ts), np.nan), where=flagged > 0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ts, recall, label="Recall")
    ax.plot(ts, precision, label="Precision")
    ax.plot(ts, flagged / len(p), label="Share of encounters flagged")
    marks = {"F2-optimal": tune_threshold(y, p, beta=2), "Chosen": THRESHOLD,
             "F1-optimal": tune_threshold(y, p)}
    align = {"F2-optimal": "center", "Chosen": "right", "F1-optimal": "left"}
    for name, t in marks.items():
        ax.axvline(t, color="k", lw=1.5 if name == "Chosen" else 0.8,
                   ls="-" if name == "Chosen" else ":")
        ax.text(t, 1.02, f"{name}\n{t:.3f}", ha=align[name], va="bottom", fontsize=8)
    ax.set(xlabel="Decision threshold", ylabel="Rate", ylim=(0, 1), xlim=(0.2, 0.8))
    ax.set_title("XGBoost threshold trade-off (out-of-fold)", pad=28)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "oof_threshold_tradeoff.png", dpi=200)
    plt.close(fig)


def plot_fairness():
    """FNR and FPR per audit group, read from the table pipeline.py saved."""
    table = pd.read_csv(ROOT / "reports" / "fairness_oof.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True,
                             gridspec_kw={"width_ratios": [4, 2, 3]})
    for ax, (attr, g) in zip(axes, table.groupby("attribute", sort=False)):
        x, w = np.arange(len(g)), 0.38
        ax.bar(x - w / 2, g["FNR"], w, label="FNR (missed readmissions)")
        ax.bar(x + w / 2, g["FPR"], w, label="FPR (false alarms)")
        ax.set_xticks(x, [f"{grp}\n(n={n:,})" for grp, n in zip(g["group"], g["n"])], fontsize=8)
        ax.set_title(attr)
    axes[0].set_ylabel("Rate")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"XGBoost error rates by group (out-of-fold, threshold = {THRESHOLD})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fairness_fnr_fpr.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    clean = load_clean()
    train, _ = split_train_test(clean)        # the held-out part is not used for anything here
    rates = save_eda_tables(load_raw(), clean, train)
    plot_class_balance(rates)
    plot_readmission_rates(rates)
    print(f"Saved 4 exploratory tables to {REPORT_DIR}")

    oof = pd.read_csv(PROCESSED_DIR / "oof_predictions.csv")
    plot_roc_pr(oof)
    plot_threshold_tradeoff(oof)
    plot_fairness()
    print(f"Saved 5 figures to {FIG_DIR}")