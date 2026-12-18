#============================================
# Imports
#============================================

import pandas as pd
import numpy as np
import json
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

#============================================
# Load Dataset
#============================================

Diabetes = pd.read_csv(
    "data/diabetic_data.csv"
)

#============================================
# Missing Value Treatment
#============================================

missing_list = [
    '?',
    '',
    ' ',
    '     ',
    'NA',
    'N/A',
    'none'
]

Diabetes = Diabetes.replace(
    missing_list,
    np.nan
)

#============================================
# Admission Category Mapping
#============================================

admission_type_map = {
    1: "Emergency",
    2: "Urgent",
    3: "Elective",
    4: "Newborn",
    5: "Not Available",
    6: np.nan,          # NULL
    7: "Trauma Center",
    8: "Not Mapped"
}
discharge_disposition_map = {
    1: "Discharged to home",
    2: "Transferred to short term hospital",
    3: "Transferred to SNF",
    4: "Transferred to ICF",
    5: "Transferred to inpatient care institution",
    6: "Home health service",
    7: "Left AMA",
    8: "Home IV provider",
    9: "Admitted inpatient same hospital",
    10: "Neonate aftercare transfer",
    11: "Expired",
    12: "Still patient/outpatient return",
    13: "Hospice Home",
    14: "Hospice Facility",
    15: "Medicare swing bed",
    16: "Outpatient referral another institution",
    17: "Outpatient referral this institution",
    18: np.nan,     # NULL
    19: "Expired at home hospice",
    20: "Expired in medical facility hospice",
    21: "Expired location unknown hospice",
    22: "Transferred to rehab facility",
    23: "Transferred to long term care hospital",
    24: "Transferred to Medicaid nursing facility",
    25: "Not Mapped",
    26: "Unknown",
    27: "Transferred to federal healthcare facility",
    28: "Transferred to psychiatric hospital",
    29: "Transferred to Critical Access Hospital",
    30: "Other healthcare institution"
}
admission_source_map = {
    1: "Physician Referral",
    2: "Clinic Referral",
    3: "HMO Referral",
    4: "Transfer from Hospital",
    5: "Transfer from SNF",
    6: "Transfer from Healthcare Facility",
    7: "Emergency Room",
    8: "Court/Law Enforcement",
    9: "Not Available",
    10: "Transfer from Critical Access Hospital",
    11: "Normal Delivery",
    12: "Premature Delivery",
    13: "Sick Baby",
    14: "Extramural Birth",
    15: "Not Available",
    17: np.nan,      # NULL
    18: "Transfer from Home Health Agency",
    19: "Readmission Same Home Health Agency",
    20: "Not Mapped",
    21: "Unknown",
    22: "Transfer from Hospital Inpatient Same Facility",
    23: "Born Inside Hospital",
    24: "Born Outside Hospital",
    25: "Transfer from Ambulatory Surgery Center",
    26: "Transfer from Hospice"
}

Diabetes['admission_type'] = Diabetes['admission_type_id'].map(admission_type_map)
Diabetes['discharge_disposition'] = Diabetes['discharge_disposition_id'].map(discharge_disposition_map)
Diabetes['admission_source'] = Diabetes['admission_source_id'].map(admission_source_map)

#============================================
# Remove Redundant Variables
#============================================

Diabetes = Diabetes.drop(
    [
        "encounter_id",
        "patient_nbr",
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id"
    ],
    axis=1
)

Diabetes = Diabetes.drop(
    [
        "weight",
        "payer_code"
    ],
    axis=1
)
#============================================
# Age Conversion
#============================================

def age_to_midpoint(age):

    if pd.isna(age):
        return np.nan

    age = age.replace(
        "[",
        ""
    ).replace(
        ")",
        ""
    )

    low, high = age.split("-")

    return (
        int(low)
        + int(high)
    ) / 2

Diabetes["age_midpoint"] = (
    Diabetes["age"]
    .apply(age_to_midpoint)
)

#============================================
# Missing Value Imputation
#============================================

num_cols = Diabetes.select_dtypes(
    include=[np.number]
).columns

for col in num_cols:

    Diabetes[col] = Diabetes[col].fillna(
        Diabetes[col].median()
    )
cat_cols = Diabetes.select_dtypes(
    exclude=[np.number]
).columns

for col in cat_cols:

    Diabetes[col] = Diabetes[col].fillna(
        "Missing"
    )

#============================================
# Feature Creation
#============================================

Diabetes["total_visits"] = (
    Diabetes["number_outpatient"]
    + Diabetes["number_emergency"]
    + Diabetes["number_inpatient"]
)

Diabetes["medication_per_day"] = (
    Diabetes["num_medications"]
    / Diabetes["time_in_hospital"]
)

#============================================
# Multicollinearity Check (VIF)
#============================================

num_vars = Diabetes.select_dtypes(
    include=[np.number]
).columns

X_vif = Diabetes[num_vars]

vif = pd.DataFrame({

    "feature": X_vif.columns,

    "VIF": [

        variance_inflation_factor(
            X_vif.values,
            i
        )

        for i in range(
            X_vif.shape[1]
        )
    ]
})

print(
    vif.sort_values(
        by="VIF",
        ascending=False
    )
)

#============================================
# Prepare Predictors and Target
#============================================

X = Diabetes.drop(
    "readmitted",
    axis=1
)

y = Diabetes["readmitted"]

#============================================
# Encode Features
#============================================

X = pd.get_dummies(
    X,
    drop_first=True
)

le = LabelEncoder()

y = le.fit_transform(y)

#============================================
# Random Forest Feature Selection
#============================================

rf_fs = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_fs.fit(
    X,
    y
)

feature_importance = pd.DataFrame({

    "feature": X.columns,

    "importance":
        rf_fs.feature_importances_
})

top_features = (
    feature_importance
    .sort_values(
        "importance",
        ascending=False
    )
    .head(50)["feature"]
    .tolist()
)

X_selected = X[
    top_features
]

#============================================
# Train Test Split
#============================================

X_train, X_test, y_train, y_test = (
    train_test_split(
        X_selected,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )
)

#============================================
# Model Training
#============================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

#============================================
# Predictions
#============================================

y_pred = model.predict(
    X_test
)

#============================================
# Model Evaluation
#============================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="macro"
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

roc_auc = roc_auc_score(
    pd.get_dummies(y_test),
    pd.get_dummies(y_pred),
    multi_class="ovr"
)

#============================================
# Results
#============================================

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

#============================================
# Save Artifacts
#============================================

joblib.dump(
    model,
    "artifacts/model.pkl"
)

metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc
}

with open(
    "artifacts/metrics.json",
    "w"
) as f:
    json.dump(
        metrics,
        f,
        indent=4
    )

vif.to_json(
    "artifacts/vif.json",
    orient="records",
    indent=4
)