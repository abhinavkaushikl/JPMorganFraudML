<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
    <img alt="CreditFraudDetection" src="assets/banner-dark.svg">
  </picture>
</p>

<p align="center">
  <img src="assets/badges/transactions.svg" alt="200k transactions">
  <img src="assets/badges/rocauc.svg" alt="0.996 ROC-AUC (RandomForest)">
  <img src="assets/badges/fraudrate.svg" alt="5.04% fraud rate">
  <img src="assets/badges/models.svg" alt="RandomForest + LightGBM">
</p>

<p align="center"><b>
  <a href="#what-this-is">What this is</a> ·
  <a href="#the-pipeline">The pipeline</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#results">Results</a> ·
  <a href="#the-rag-explainer">RAG explainer</a> ·
  <a href="#project-layout">Layout</a>
</b></p>

# CreditFraudDetection

A bank-transaction fraud classifier: 200,000 transactions, **5.04%** of
them fraudulent (an 18.8:1 imbalance), trained as **RandomForest** and
**LightGBM** side by side and tracked in MLflow — plus a Streamlit RAG app
that lets you ask, in plain English, *why* a transaction was flagged.

## What this is

<table>
<tr>
<td width="50%" valign="top">

**🧾 Real ITSM-grade feature engineering**

Temporal features (`Is_Night`, `Is_Weekend`), money features
(`Balance_After_Transaction`, `Amount_Per_Balance`, a 95th-percentile
`Is_Large_Transaction` flag, per-customer `Daily_Spend`), and age/device
features. (`src/features/featureengineering.py`)

</td>
<td width="50%" valign="top">

**📐 Skew-aware normalization**

Every numeric column gets `StandardScaler`, `RobustScaler` or
`MinMaxScaler` depending on its measured skewness and coefficient of
variation — not one scaler forced on everything.
(`src/features/normalization.py`)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**⚖️ SMOTE only when it's actually needed**

`ImbalanceMonitor` logs the real class split and imbalance ratio to MLflow
first, and only resamples if the ratio exceeds 10 — this dataset's 18.8
cleared that bar. (`src/features/handlingimbalance.py`)

</td>
<td width="50%" valign="top">

**🔀 A genuine parallel fork**

RandomForest and LightGBM are trained **and** evaluated in separate OS
processes via `multiprocessing.Pool`, not one after the other.
(`Training_pipeline.py`)

</td>
</tr>
</table>

## The pipeline

```
raw transaction (200,000 rows)
   → null handling        logged to MLflow per-column
   → feature engineering  temporal + money + age + device features
   → normalization        per-column scaler chosen by skew
   → SMOTE balance        18.8:1 → balanced, only because it's imbalanced
   → ┬→ RandomForest  ─┐
     └→ LightGBM      ─┴→ trained + evaluated in parallel, MLflow-tracked
```

This is exactly [`dataprocessing_pipeline()`](Training_pipeline.py) —
every stage above is a real, wired call, including the parallel fork:

```python
model_configs = [
    {"model_type": "rf",   "save_path": "models/randomforest.pkl", "name": "RandomForest"},
    {"model_type": "lgbm", "save_path": "models/lightgbm.pkl",     "name": "LightGBM"},
]
model_paths = train_models_parallel(X_train, y_train, model_configs)
evaluate_models_parallel(model_configs, X_test, y_test)
```

<details>
<summary><b>What the feature-engineering step actually derives</b></summary>

- **Temporal:** `Transaction_Hour`, `Is_Night` (hour 0–6), `Is_Weekend`.
- **Money:** `Balance_After_Transaction`, `Amount_Per_Balance`,
  `Is_Large_Transaction` (above the 95th percentile of transaction
  amount), `Daily_Spend` (summed per customer per day).
- **Age:** `Age_Group` (Young / Adult / Senior), `Is_Senior`, `Is_Youth`.
- **Device/location** features derived the same way.

`Customer_Name`, `Transaction_ID`, `Customer_Contact` and `Customer_Email`
are dropped before any of this — direct identifiers, not predictive
signal.

</details>

## Run it

```bash
pip install -r requirements.txt
python Training_pipeline.py
```

This loads `data/raw/Bank_Transaction_Fraud_Detection.csv`, runs every
stage above, and writes `models/randomforest.pkl` and
`models/lightgbm.pkl`, plus evaluation artifacts (confusion matrix, ROC
curve, feature importances) to `evaluation_results/`.

> **Before running:** [`config/config.yaml`](config/config.yaml) has
> machine-local Windows paths (`C:/Users/...`) from the original
> environment — update `data.raw_data_path` / `data.processed_data_path`
> for yours. `mlflow.tracking_uri` points at `http://localhost:5000`; start
> `mlflow ui` first, or point it at your own tracking server.

## Results

MLflow-logged metrics from the runs already in [`mlruns/`](mlruns/):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **RandomForest** | 0.9737 | 1.0000 | 0.9474 | 0.9730 | **0.9959** |
| **LightGBM** | 0.9719 | 1.0000 | 0.9438 | 0.9711 | 0.9739 |

Precision of 1.0 on both means **zero false positives** in this
evaluation split — every transaction the models flagged as fraud actually
was fraud; recall in the mid-0.94s means a small slice of real fraud still
gets missed. Full confusion matrices, ROC curves and per-feature
importances are in [`evaluation_results/`](evaluation_results/) (tracked
with Git LFS) and mirrored as MLflow artifacts under
[`mlartifacts/`](mlartifacts/).

## The RAG explainer

[`LLM_reasoning.py`](LLM_reasoning.py) is a separate Streamlit app — not
wired into the training pipeline — that answers plain-English questions
about *why* a transaction was flagged:

```bash
streamlit run LLM_reasoning.py
```

Upload a fraud-data CSV (and optionally a feature-importance CSV), pick a
Flan-T5 size, and it builds real `Document` objects per transaction
(fraud label + top contributing features), embeds them with
`sentence-transformers/all-MiniLM-L6-v2` into a FAISS index, and answers
through a LangChain `RetrievalQA` chain — plus a direct customer-ID
lookup tab that bypasses retrieval entirely for an exact match.

## Project layout

```
Training_pipeline.py          the wired entry point (null → features → normalize → SMOTE → RF+LightGBM)
LLM_reasoning.py               standalone Streamlit RAG explainer (not called from the pipeline)
src/
  dataloaders/load_data.py     DataLoader + CategoricalColumns / TargetColumn enums
  features/
    nullvaluehandler.py        DataProcessor, NullValueMonitor
    featureengineering.py      FeatureEngineer — temporal/money/age/device features
    normalization.py           Noramalization — per-column scaler by skew
    handlingimbalance.py       ImbalanceMonitor — logs + conditionally applies SMOTE
    mlflowsetup.py             MLflowConfig
  models/
    train_model.py             ModelTrainer (RandomForest / LightGBM)
    evaluate.py                 ModelEvaluator
    predict.py                  inference entry point
  utils/confighandler.py        ConfigReader (reads config/config.yaml)
data/raw/                       Bank_Transaction_Fraud_Detection.csv (200,000 rows, Git LFS)
data/LLMdataprep/                Predict.csv for the RAG app
evaluation_results/              per-model metrics, confusion matrices, ROC curves (Git LFS)
models/                         saved randomforest.pkl / lightgbm.pkl (Git LFS)
mlruns/ , mlartifacts/           MLflow experiment tracking data
notebooks/                      EDA, training and feature-engineering notebooks
config/config.yaml               data/model paths + MLflow tracking URI (needs updating — see Run it)
```

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/footer-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/footer-light.svg">
    <img alt="" src="assets/footer-dark.svg">
  </picture>
</p>
