# Health Insurance Cost Predictor

A Streamlit application that estimates health-insurance cost from an applicant profile. The prediction pipeline uses two pre-trained models: one for younger applicants (age 25 and under) and another for applicants over 25.

> **Disclaimer:** This project provides a model estimate for educational or demonstration purposes. It is not an insurance quote, underwriting decision, or financial advice.

## Highlights

- Simple Streamlit form for demographic, health, income, and plan details
- Age-based model selection for two applicant segments
- Consistent feature engineering and category encoding before inference
- Cohort-specific saved scalers and pre-trained model artifacts

## How it works

### Age-based model selection

The application splits predictions at age **25**:

| Applicant age | Scaler used | Model used |
| --- | --- | --- |
| `Age <= 25` | `artifacts/scaler_young.joblib` | `artifacts/model_young.joblib` |
| `Age > 25` | `artifacts/scaler_rest.joblib` | `artifacts/model_rest.joblib` |

The same rule is applied twice by the app: first while scaling the input features, then while choosing the model. This ensures each model receives values transformed with the scaler saved for its own age segment.

The project’s `model_segmentation.jpeg` illustrates this age-based split.

### Input preprocessing

Before prediction, `prediction_helper.py` constructs a one-row DataFrame with the exact model feature layout:

- Numeric fields: age, number of dependants, income in lakhs, and genetical risk.
- Insurance plan encoding: `Bronze = 1`, `Silver = 2`, `Gold = 3`.
- Binary/dummy features for gender, region, marital status, BMI category, smoking status, and employment status.
- Medical history is converted to `normalized_risk_score`.

For medical history, the helper assigns risk points of diabetes `6`, heart disease `8`, high blood pressure `6`, thyroid `5`, and no disease `0`. Combined conditions are split on `" & "`, summed, and normalized by the maximum score of `14`:

```text
normalized_risk_score = total_risk_score / 14
```

Categories that are not explicitly represented by a dummy column are handled by the all-zero reference state. For example, Female, Northeast, Married, Normal BMI, No Smoking, and Freelancer (or the blank employment option) use the reference encoding.

### Normalization and scaling

The app loads two serialized scaler objects. Each provides:

- `cols_to_scale`: the feature columns expected to be transformed
- `scaler`: the fitted scaler used to transform those columns

The preprocessing code temporarily adds an `income_level` column because the saved scaler expects it, applies the relevant cohort scaler to its configured columns, and removes that temporary column before prediction. No new scaler is fit when the app runs.

## Streamlit interface

The interface presents the following inputs in a four-row, three-column form:

- Age, number of dependants, income in lakhs
- Genetical risk, insurance plan, employment status
- Gender, marital status, BMI category
- Smoking status, region, medical history

Selecting **Predict** sends the form values through `predict()` and displays the returned whole-number estimate as the predicted health insurance cost.

## Setup

### Prerequisites

- Python 3.10 or later is recommended.
- The model and scaler artifacts must be present in an `artifacts/` folder beside `main.py`.

### Install and run

1. Clone or download this project.
2. Create and activate a virtual environment (recommended).
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Confirm the artifact files exist:

   ```text
   artifacts/
   ├── model_young.joblib
   ├── model_rest.joblib
   ├── scaler_young.joblib
   └── scaler_rest.joblib
   ```

5. Start the application:

   ```bash
   streamlit run main.py
   ```

Streamlit will print a local URL (normally `http://localhost:8501`) to open in a browser.

## Project structure

```text
.
├── main.py                     # Streamlit user interface
├── prediction_helper.py        # Feature engineering, scaling, and inference
├── requirements.txt            # Python dependencies
├── model_segmentation.jpeg     # Diagram of the age-based model split
├── artifacts/
│   ├── model_young.joblib      # Model for age <= 25
│   ├── model_rest.joblib       # Model for age > 25
│   ├── scaler_young.joblib     # Scaler for age <= 25
│   └── scaler_rest.joblib      # Scaler for age > 25
└── *.ipynb / *.xlsx            # Optional exploration, training, or source-data files
```

## Dependencies

The pinned runtime dependencies are listed in `requirements.txt`:

- pandas 3.0.5
- NumPy 2.5.3
- Streamlit 1.64.0
- joblib 1.6.0
- scikit-learn 1.7.2
- XGBoost 3.4.1

## Limitations and considerations

- Predictions are only as reliable as the training data and the saved model artifacts; model accuracy metrics and training methodology are not surfaced by the app.
- The app performs only the encodings defined in `prediction_helper.py`. New categories need corresponding preprocessing and retraining or compatible artifact updates.
- The form constrains several numeric ranges, but it does not add custom validation or warning messages for unusual combinations of inputs.
- Artifact files must remain compatible with the feature order, feature names, and library versions in this project.
- The output is cast to an integer, so any fractional component returned by the underlying model is not shown.

app link - https://healthcareinsurancepremiumprediction-ml.streamlit.app/
