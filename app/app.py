"""Small demo app: readmission risk score for one hospital stay.

Run from the project root:
    python scripts/pipeline.py --save-model      (once, creates models/final_model.joblib)
    streamlit run app/app.py

The user enters ten selected inputs. All other inputs are set to the values of a typical
patient in the training data (median or most frequent level). This includes the inputs for
the individual drugs and for a change of medication: they keep their typical values whatever
is chosen for "Any diabetes medication prescribed", and the page says so.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))        # the saved model refers to functions in scripts/pipeline.py
MODEL_FILE = ROOT / "models" / "final_model.joblib"

DISCHARGE = {1: "Home", 6: "Home with home health service", 3: "Skilled nursing facility",
             2: "Another short-term hospital", 22: "Rehabilitation facility",
             5: "Other inpatient institution", 4: "Intermediate care facility",
             7: "Left against medical advice", 18: "Not recorded", 25: "Not mapped"}
AGE_BANDS = {f"{low}-{low + 9}": low + 5 for low in range(0, 100, 10)}      # "70-79" -> midpoint 75


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_FILE)


def diagnosis_groups(row):
    """Number of distinct diagnosis groups among the three diagnoses (same rule as in data_prep.py)."""
    return len({row["diag_1"], row["diag_2"], row["diag_3"]} - {"Missing"})


st.set_page_config(page_title="Readmission risk demo", layout="centered")
st.title("30-day readmission risk at discharge")
st.caption("Educational demo for patients with diabetes. Not a medical device and not for clinical use.")

if not MODEL_FILE.exists():
    st.error("The model file models/final_model.joblib was not found.")
    st.markdown("Create it once from the project root, then reload this page:")
    st.code("python scripts/data_prep.py\npython scripts/pipeline.py --save-model", language="bash")
    st.stop()

bundle = load_bundle()
defaults, levels = bundle["defaults"], bundle["levels"]

st.subheader("Patient and stay")
left, right = st.columns(2)
with left:
    inpatient = st.number_input("Inpatient stays in the prior year", 0, 25, int(defaults["number_inpatient"]))
    emergency = st.number_input("Emergency visits in the prior year", 0, 80, int(defaults["number_emergency"]))
    outpatient = st.number_input("Outpatient visits in the prior year", 0, 45, int(defaults["number_outpatient"]))
    days = st.number_input("Days in hospital", 1, 14, int(defaults["time_in_hospital"]))
    diagnoses = st.number_input("Number of diagnoses on record", 1, 16, int(defaults["number_diagnoses"]))
with right:
    codes = [c for c in levels["discharge_disposition_id"] if c in DISCHARGE]
    discharge = st.selectbox("Discharged to", codes, index=codes.index(defaults["discharge_disposition_id"]),
                             format_func=DISCHARGE.get)
    diagnosis = st.selectbox("Primary diagnosis group", levels["diag_1"],
                             index=levels["diag_1"].index(defaults["diag_1"]))
    bands = list(AGE_BANDS)
    age = st.selectbox("Age band (years)", bands, index=list(AGE_BANDS.values()).index(int(defaults["age"])))
    labs = st.number_input("Number of lab procedures", 1, 135, int(defaults["num_lab_procedures"]))
    on_medication = st.radio("Any diabetes medication prescribed", ["Yes", "No"],
                             index=["Yes", "No"].index(defaults["diabetesMed"]), horizontal=True)

# One row with the typical patient's values, overwritten by what was entered above.
row = dict(defaults)
row.update({"number_inpatient": inpatient, "number_emergency": emergency, "number_outpatient": outpatient,
            "time_in_hospital": days, "number_diagnoses": diagnoses, "discharge_disposition_id": discharge,
            "diag_1": diagnosis, "age": AGE_BANDS[age], "num_lab_procedures": labs, "diabetesMed": on_medication})
if "n_prior_visits" in row:                       # engineered features follow from the inputs
    row["n_prior_visits"] = inpatient + emergency + outpatient
    row["n_diag_groups"] = diagnosis_groups(row)

score = float(bundle["model"].predict_proba(pd.DataFrame([row])[bundle["columns"]])[0, 1])
threshold = bundle["threshold"]

st.subheader("Result")
first, second = st.columns(2)
first.metric("Risk score", f"{score:.3f}")
second.metric("Follow-up threshold", f"{threshold:.3f}")
if score >= threshold:
    st.warning("At or above the threshold: this stay would be flagged for follow-up.")
else:
    st.success("Below the threshold: this stay would not be flagged.")
st.caption("Rule: a stay is flagged when its score is at or above the threshold. Both numbers are shown "
           "with three decimals; the rule uses the unrounded values.")

st.markdown(
    "- The score ranks patients; it is **not** the probability of readmission. The model was trained with "
    "class weights, which shift the scores upward.\n"
    "- The page asks for ten selected inputs. All other inputs are set to the values of a typical patient in "
    "the training data.\n"
    "- This includes the inputs for the individual drugs (insulin, metformin and the others) and for a change "
    "of medication. They keep their typical values whatever is chosen under \"Any diabetes medication "
    "prescribed\", so the combination that is scored may not describe a real patient.\n"
    "- The model was built on hospital data from 1999 to 2008 for a course project. It must not be used for "
    "decisions about real patients.")
