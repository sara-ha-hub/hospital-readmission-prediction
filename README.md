# Predicting 30-Day Hospital Readmission for Patients with Diabetes

This project builds a binary classifier that uses information available at discharge to predict whether a patient with diabetes will be readmitted within 30 days. A hospital could use the risk score to decide which patients get a follow-up call or a medication review after they go home.

It is the final project for DADS 7275 (Machine Learning and Data Analytics) at Northeastern University. Modeling, interpretation, the fairness audit, the cost analysis and the one evaluation on the held-out test set are done (see [Status](#status)).

## Results

The final model is XGBoost; L1-regularized logistic regression is the baseline. Both were selected and tuned with 5-fold cross-validation on the training split, with folds grouped by patient. The test set (20% of patients) was evaluated once, after the model, the threshold, the evaluation code and the cost assumptions were fixed; no test-set performance informed any choice. Earlier exploratory work did use outcomes of patients who are now in the test set (see [Use of the held-out patients](#use-of-the-held-out-patients)).

| Metric | Logistic regression (baseline) | XGBoost (final) |
|---|---|---|
| ROC-AUC, CV mean ± SD | 0.665 ± 0.007 | 0.674 ± 0.008 |
| PR-AUC, CV mean ± SD | 0.213 ± 0.013 | 0.228 ± 0.015 |
| ROC-AUC, test | 0.663 [0.650, 0.676] | 0.671 [0.657, 0.684] |
| PR-AUC, test | 0.218 [0.201, 0.239] | 0.231 [0.212, 0.253] |
| Recall, test | 0.612 [0.589, 0.635] | 0.609 [0.587, 0.631] |
| Precision, test | 0.175 [0.165, 0.185] | 0.180 [0.170, 0.190] |
| False-positive rate, test | 0.371 [0.362, 0.379] | 0.358 [0.349, 0.366] |
| Share of stays flagged, test | 39.8% | 38.6% |
| Top-decile lift, test | 2.29 [2.13, 2.48] | 2.39 [2.23, 2.57] |

Brackets are 95% intervals from a patient-level bootstrap (2,000 resamples of patients, not stays). PR-AUC means average precision (`average_precision_score`) throughout. The base rate is 11.4%, so a random ranking has a PR-AUC of about 0.11.

The outcome is an inpatient readmission within 30 days as recorded in the dataset (code `<30`). Planned returns cannot be told apart from unplanned ones. The source (Strack et al., 2014) states that the continuity of a patient's encounters is preserved within the same health system and that out-of-network care is not captured, so a return to a hospital outside the patient's health system would not appear as a readmission.

The score was evaluated at discharge, with all inputs in their final state. Two of them, the length of stay and the discharge destination, are final only then, and the destination is the second-largest driver of the score. Using the score earlier in the stay, to start work before discharge, would require checking which inputs are final at that point and validating the model again on those inputs.

XGBoost is better than the baseline, but only slightly. On the test set the paired difference is +0.008 in ROC-AUC [0.003, 0.012] and +0.013 in PR-AUC [0.006, 0.020]. Both intervals exclude zero.

![ROC and precision-recall curves on the test set](reports/figures/test_roc_pr.png)

### Project objectives

| Objective | Target | Test-set result | Met? |
|---|---|---|---|
| O1. Predict readmission risk | ROC-AUC ≥ 0.65; paired interval of the difference to the baseline above 0 | 0.671; difference +0.008 [0.003, 0.012] | Yes |
| O2. Find high-risk patients | Recall ≥ 0.60; precision clearly above the base rate (read as: lower bound of the 95% interval above the base rate) | Recall 0.609; precision 0.180 [0.170, 0.190], base rate 0.114 | Yes |
| O3. Prioritize patients | PR-AUC about twice the base rate (read as: ratio of PR-AUC to the base rate ≥ 2.0); top-decile lift ≥ 2.0 | Ratio 2.03 (PR-AUC 0.231, base rate 0.114); lift 2.39 | Yes |
| O4. Explain the main risk factors | Stable, plausible top drivers | Nine of the top ten drivers are in the top ten of all five fold models | Descriptive |
| O5. Verify fairness | Gaps reported with intervals | Two gaps are both distinguishable from zero and larger than 0.10 (see below) | Reported |
| O6. Show practical value | Positive net benefit versus no intervention | Positive in all 27 combinations of the assumptions | Yes |

### Decision threshold

The threshold is the highest one whose out-of-fold recall is at least 0.60. For XGBoost that is 0.490. It is derived from the five fold models and then applied to the model refitted on the whole training split. At this threshold the model flags 38.6% of test stays and catches 60.9% of readmissions.

![Threshold trade-off](reports/figures/oof_threshold_tradeoff.png)

### What drives the predicted risk

Prior inpatient stays and discharge disposition carry about a third of the model's total SHAP contribution. The ranking is stable: nine of the ten strongest variables are in the top ten of every fold model. Permutation importance and the logistic coefficients point to the same two variables.

![SHAP importance](reports/figures/shap_importance.png)

### Fairness audit

The audit compares the false-negative rate (missed readmissions) and the false-positive rate (false alarms) across race, gender and age at the single global threshold. Race is not a model input; it is used only here. Each gap is a group's rate minus the rate of a reference group, and it is flagged only when its 95% interval excludes zero. The primary audit uses the test set; a secondary audit uses out-of-fold predictions of the training split, which has four times more data.

- **Age.** Patients aged 70 and older get more false alarms than patients under 50: +0.186 [0.161, 0.212] on the test set. This is the largest gap, and both audits agree on it. They are not missed more often.
- **Unknown race.** This small group (37 readmissions in the test set) gets fewer false alarms: −0.125 [−0.166, −0.083]. Its miss rate is higher in both audits, +0.075 [−0.092, 0.239] on the test set and +0.143 [0.061, 0.226] out-of-fold, but the interval excludes zero only in the larger secondary audit.
- **Everything else.** The other flagged gaps are smaller than 0.10. Gaps between African American and Caucasian patients are not distinguishable from zero in either audit.

The intervals are pointwise: twelve gaps are examined in each audit without adjustment, so an occasional flag would be expected by chance. The secondary audit uses data on which the model was selected. The audit describes these gaps; it does not establish their causes.

![Fairness gaps](reports/figures/fairness_gaps.png)

### Cost analysis

The analysis asks whether a follow-up program for flagged discharges would pay for itself. It counts actual true and false positives on the test set at the fixed threshold and applies three assumptions that were fixed beforehand, each with a low, base and high value: the hospital cost of one readmission ($15,200 / $18,000 / $19,900), the relative reduction in readmissions among contacted discharges (9% / 18% / 27%) and the cost of the follow-up bundle per contacted discharge ($104 / $150 / $200). Every figure below is an estimate under these assumptions, not an observed outcome.

The unit is a discharge (one follow-up episode), not a distinct patient: a patient with two stays counts twice. Net benefit is measured against usual care without the added bundle. The amounts are illustrative scenario inputs and are not all in the same price year (low readmission cost in 2018 dollars, base and high in 2024 dollars, wages from 2025).

| Policy (base case, per 1,000 discharges) | Discharges contacted | Estimated readmissions prevented | Estimated net benefit |
|---|---|---|---|
| Model: flagged discharges | 386 | 12.5 | $167,000 [$153,000, $181,000] |
| Same number of randomly chosen discharges | 386 | 7.9 | $85,000 |
| Every discharge | 1,000 | 20.5 | $219,000 |

- The model-targeted policy has a positive estimated net benefit in all 27 combinations of the assumptions. In the pessimistic case it is the only policy of the three with a positive estimate.
- Under the assumed 18% relative reduction, the model-targeted policy would prevent an estimated one readmission per 31 contacts; random contact of the same number of discharges, one per 49.
- In the base case, contacting every discharge has a higher estimated net benefit than contacting only the flagged ones. The difference is the unflagged group taken together: per 1,000 discharges, 614 more follow-up episodes would prevent an estimated 8.0 more readmissions and add about $52,000. This is an aggregate comparison (the unflagged group still contains 39% of the readmissions); it does not show that the bundle pays off for an individual patient with a low score, and in the pessimistic case the same group loses about $62,000. The model adds value when follow-up capacity is limited or when the intervention is more expensive or less effective than assumed.
- The interval reflects only the sampling of patients; the assumed effect and unit costs are held fixed. The readmission cost is an average resource cost, not the savings a hospital would realize.
- The effect is a pooled result over trials of different interventions; applying it to this bundle, this population and the level of delivery a hospital would reach is an assumption. It comes from trials of adults discharged home, while this cohort also contains children (850 stays of patients under 20) and stays discharged to other facilities. The follow-up bundle includes work before discharge, but the score was evaluated with inputs that are final only at discharge. The estimate is therefore a conditional scenario: what the observed ranking would be worth if a program with the assumed effect and costs could be attached to it.

![Net benefit of three contact policies](reports/figures/cost_policies.png)

## Data

The project uses the **Diabetes 130-US Hospitals for Years 1999-2008** dataset from the UCI Machine Learning Repository (Clore et al., 2014; Strack et al., 2014). It has 101,766 hospital stays from 71,518 patients and 50 columns. The data is not stored in this repository, so you need to download it once:

1. Go to the dataset page: <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008>
2. Click **Download** and unzip the file.
3. Create the folder `data/raw/` in the project root and copy these two files into it:
   - `diabetic_data.csv`
   - `IDS_mapping.csv` (code descriptions, used only for reference)

The folder should then look like this:

```
data/
└── raw/
    ├── diabetic_data.csv
    └── IDS_mapping.csv
```

## Setup

The code was written with Python 3.12.

```bash
git clone https://github.com/sara-ha-hub/hospital-readmission-prediction.git
cd hospital-readmission-prediction
python -m venv .venv
```

Activate the environment. On Windows (PowerShell):

```bash
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Then install the packages:

```bash
pip install -r requirements.txt
```

## How to run

Run the three scripts in order from the project root:

```bash
python scripts/data_prep.py
python scripts/pipeline.py
python scripts/figures.py
```

| Script | What it does | Output |
|---|---|---|
| `data_prep.py` | Applies fixed row-level cleaning rules, builds three row-wise features and creates the 30-day target | `data/processed/readmission_clean.csv` |
| `pipeline.py` | Training split only: cross-validates the two final models, sets the threshold, computes bootstrap intervals, the fairness audit and the cost analysis | `reports/*_oof.csv`, `reports/cv_scores.csv`, `data/processed/oof_predictions.csv` |
| `figures.py` | Writes the exploratory tables and draws all figures from saved tables and predictions (no retraining) | `reports/eda_*.csv`, `reports/figures/*.png` |

A plain `pipeline.py` run takes about five minutes and never touches the test set. The steps behind the decisions, and the test evaluation, run only when asked for:

| Command | What it does | Output in `reports/` |
|---|---|---|
| `python scripts/pipeline.py --ablation` | Cross-validation with and without the new features, and with log-scaled visit counts | `ablation_features.csv` |
| `python scripts/pipeline.py --mi` | Mutual-information feature selection inside the folds | `ablation_mi.csv` |
| `python scripts/pipeline.py --tune` | Grid search for the baseline, random search for XGBoost | `tuning_*.csv` |
| `python scripts/pipeline.py --smote` | SMOTE-NC instead of class weights | `smote_comparison.csv` |
| `python scripts/pipeline.py --weight-check` | Robustness check: class weight from each fold's own labels (fold scores and threshold) | `pos_weight_check.csv` |
| `python scripts/pipeline.py --interpret` | SHAP values, permutation importance, coefficients and error analysis on the training folds | `shap_*.csv`, `permutation_importance.csv`, `lr_coefficients.csv`, `error_analysis.csv` |
| `python scripts/pipeline.py --test` | The plain run, then the one evaluation on the held-out patients | `*_test.csv`, `model_comparison.csv` |
| `python scripts/pipeline.py --save-model` | Fits the final model on the training split and saves it for the app | `models/final_model.joblib` (not in git) |

### Run the notebook

`notebooks/readmission_final.ipynb` contains the whole pipeline in one file, from the raw data to the test evaluation, with an explanation before each step. It does not import the scripts and writes nothing into the project. It needs only `data/raw/diabetic_data.csv`: it also runs when copied to an empty folder with that file. Inside the project, its last cell checks its tables against the saved ones in `reports/` (file names, shapes, column labels, missing values, text and numbers) and stops with an error if anything differs; elsewhere that check is skipped. After each experiment it asserts that the stored feature sets and hyperparameters are the ones the experiment produces. Its setup section lists the tested Python and package versions.

```bash
jupyter notebook notebooks/readmission_final.ipynb
```

Choose **Restart & Run All**. A full run retrains the models several hundred times and takes about 25 minutes on a 10-core laptop. Setting `RUN_EXPERIMENTS = False` in the setup cell skips the experiments and brings it down to about 14 minutes; the final check then leaves out only the seven experiment tables, by name, and still reports any other missing table. The parallel steps start one worker process per core; on a machine with little memory, set `N_JOBS = 1` in the setup cell (in the scripts: `N_JOBS` in `scripts/pipeline.py`). This makes the run slower and changes no reported result: XGBoost is fixed at one thread, so its scores are identical, and the baseline's scores can differ only in the 16th decimal place, with the same ranking, threshold and metrics.

### Run the app

The app shows the risk score for one hospital stay. It asks for ten selected inputs and fills the rest with the values of a typical patient in the training data. The inputs for the individual drugs and for a change of medication are among those that stay at typical values, whatever is chosen for "Any diabetes medication prescribed", so the combination that is scored may not describe a real patient; the page says so. The score and the threshold are shown with three decimals, and a stay is flagged when its score is at or above the threshold. It is an educational demo, not a tool for clinical use.

```bash
python scripts/pipeline.py --save-model
streamlit run app/app.py
```

## Method

**Cleaning (`data_prep.py`).** Only fixed rules that do not learn from the data run here, so they can safely run before the split:

- `?` is read as missing. `None` in the lab columns means "test not done" and is kept as its own value.
- Stays that ended in death or in discharge to hospice (2,423) are removed: the score is meant for patients who leave the hospital alive and are candidates for follow-up. Three rows with an invalid gender are also removed.
- The target `readmit_30d` is 1 for readmission within 30 days and 0 otherwise.
- `encounter_id`, `weight` (97% missing), `payer_code` (40% missing), two drugs that were never prescribed and ten drugs used in under 0.1% of stays are dropped.
- ICD-9 diagnosis codes are mapped to nine clinical groups, following Strack et al. (2014). Age bands are replaced by their midpoints.
- Three features are added: total visits in the prior year, the number of drugs with a dose change, and the number of distinct diagnosis groups.

The result has 99,340 stays from 69,987 patients and 38 columns, with 11.4% positives.

**Modeling (`pipeline.py`).**

- About 23% of patients have more than one stay. To keep a patient's stays from appearing on both sides of a split, 20% of patients are held out as a test set and all cross-validation uses `StratifiedGroupKFold` on `patient_nbr`.
- Scaling, one-hot encoding and grouping of rare categories run inside a scikit-learn `Pipeline`, so they are fit on the training folds only.
- Models: L1-regularized logistic regression with balanced class weights (baseline), and XGBoost with `scale_pos_weight`. The final model is the one with the higher mean cross-validated PR-AUC.
- Hyperparameters: a grid over six roughly log-spaced values of `C` for the baseline (`C` is the inverse of the regularization strength), and 30 random draws over six XGBoost parameters (random search: Bergstra & Bengio, 2012), both scored by PR-AUC in the same folds. The hand-set starting values were candidates too. `reports/tuning_search_space.csv` lists the ranges and the chosen values.
- Class imbalance is handled with class weights and the threshold, not with resampling. The XGBoost class weight is one ratio computed from all training labels and reused in every fold, the single step not refitted inside the folds; `reports/pos_weight_check.csv` shows that fold-specific ratios change the fold scores by at most 0.0005 and the recall-rule threshold by 0.00007 (0.48972 against 0.48979; both are 0.490). The sensitivity check left the submitted model, threshold and test results unchanged.

**Evaluation (`evaluation.py`).**

- Every interval comes from one patient-level bootstrap: patients are resampled, all their stays move together, and every statistic is computed on the same 2,000 resamples.
- A single global threshold is used for all groups. Age and gender are already model inputs. Group-specific thresholds would make the decision rule itself depend on group membership and would make race, which is not a model input, an input at the time of the decision; one threshold per group also cannot in general equalize FNR and FPR at the same time.
- Interpretation uses the training folds only: each fold model is explained on the fold it did not see.
- Scores are kept as 64-bit numbers from the moment they are produced. `pipeline.py` reads each saved prediction file back and checks that every stay falls on the same side of the threshold as in memory, and the error profile is checked against the counts in `metrics_oof.csv`.

### Use of the held-out patients

- In the final pipeline, two steps use the outcomes of all patients: the overall readmission rate of the cleaned data, and the stratification of the train/test split.
- Earlier in the project, exploratory summaries used outcomes of patients who are now in the test set. A first exploratory notebook (in the git history, since removed) computed readmission rates by group on all stays, built its one-hot columns on all rows and compared three models on a random split of each patient's first stay. The mid-project report showed readmission rates by prior inpatient stays, discharge destination, HbA1c and primary diagnosis on all 99,340 cleaned stays.
- The two came at different points. The early notebook came before the split. The mid-project summaries came after it (that report already used the present split, with 79,473 training and 19,867 test stays) but before the final model and the threshold were frozen.
- In the final notebook and in `figures.py`, the group-specific readmission counts and rates were recomputed on training patients only. Group sizes and shares use all 99,340 stays.
- Model, feature, hyperparameter and threshold selection used training results only. No test-set performance informed any choice.
- "Evaluated once" therefore means one final evaluation after all choices were frozen, not that nothing about those patients had been seen before. The earlier exploration is a limitation: its effect on the reported test performance was not measured and cannot be quantified.

**Tested and not adopted.** Each has a table in `reports/`.

| Idea | Result | Decision |
|---|---|---|
| Three new features for the baseline | PR-AUC −0.0001 | Not kept for the baseline; kept for XGBoost (+0.0002). Rule: keep if the mean CV PR-AUC does not decrease |
| Log-scaled visit counts for the baseline | PR-AUC −0.006 | Not kept (same rule) |
| Mutual-information selection (top 75% or 50% of columns) | At most +0.0002 | Not adopted. Rule: adopt only if the mean gain exceeds the fold-to-fold SD of the score (0.013 for the baseline, 0.014 for XGBoost); a practical hurdle, not a significance test |
| SMOTE-NC instead of class weights | ROC-AUC 0.628 against 0.674; PR-AUC 0.188 against 0.228 | Not adopted |
| Random forest as a third model | Not run | Dropped: the two models are already almost level |

## Project structure

```
hospital-readmission-prediction/
├── data/                  # not in git; see "Data" above
│   ├── raw/               # diabetic_data.csv, IDS_mapping.csv from UCI
│   └── processed/         # created by the scripts
├── scripts/
│   ├── data_prep.py       # row-level cleaning, new features and target
│   ├── pipeline.py        # split, models, cross-validation, threshold; entry point for all flags
│   ├── evaluation.py      # metrics, patient-level bootstrap, fairness gaps, cost analysis
│   ├── experiments.py     # ablations, hyperparameter search, SMOTE-NC comparison
│   ├── interpret.py       # SHAP, permutation importance, coefficients, error analysis
│   └── figures.py         # exploratory tables and all figures
├── notebooks/
│   └── readmission_final.ipynb   # the whole pipeline in one executed notebook
├── reports/
│   ├── *.csv              # result tables (see "How to run")
│   └── figures/           # PNG figures
├── app/
│   └── app.py             # Streamlit demo app
├── models/                # not in git; created by pipeline.py --save-model
├── requirements.txt
└── README.md
```


## Status

Done:

- [x] Row-level data cleaning and three engineered features
- [x] Patient-grouped train/test split and cross-validation
- [x] Exploratory analysis on the training split
- [x] Logistic regression baseline and XGBoost, with hyperparameter search
- [x] Feature ablation, mutual-information selection and SMOTE-NC as comparisons
- [x] Decision threshold from out-of-fold predictions
- [x] Patient-level bootstrap intervals for all metrics and for the difference between the models
- [x] Fairness audit with signed gaps and intervals (test set and out-of-fold)
- [x] SHAP values, permutation importance, logistic coefficients and error analysis
- [x] Cost analysis of a follow-up program
- [x] One evaluation on the test set
- [x] Stand-alone notebook with the whole pipeline
- [x] Streamlit demo app

Next:

- [ ] Final report

## References

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US hospitals for years 1999-2008* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International, 2014*, Article 781670. https://doi.org/10.1155/2014/781670

## Author

Sara Haghani, Northeastern University
