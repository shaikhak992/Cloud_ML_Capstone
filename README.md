# Cloud ML Capstone – Predictive Maintenance

## 1. Project Overview

This project develops a machine learning model to predict machine failures using the AI4I 2020 Predictive Maintenance Dataset.

The objective is to identify potential machine failures from operational measurements so that maintenance can be planned before failures occur.

## 2. Dataset

- **Source:** UCI Machine Learning Repository – AI4I 2020 Predictive Maintenance Dataset
- **DOI:** https://doi.org/10.24432/C5HS5C
- **Licence:** CC BY 4.0
- **Records:** 10,000
- **Target:** `Machine failure`

Six input features were used:
- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Identifier columns and failure-mode indicators were excluded to avoid data leakage.

Dataset SHA-256:

`dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`

## 3. Model Development

The dataset was divided using stratified sampling:
- Training: 70% (7,000 records)
- Validation: 15% (1,500 records)
- Testing: 15% (1,500 records)

A majority-class baseline was compared with an XGBoost classifier.

The XGBoost model used 100 estimators, maximum depth 4, learning rate 0.1, and class weighting to address class imbalance.

## 4. Test Results

The following results were obtained on the held-out test set:

| Metric | Result |
|---|---:|
| Accuracy | 95.53% |
| Precision (failure class) | 42.31% |
| Recall (failure class) | 86.27% |
| F1-score (failure class) | 56.77% |

Confusion matrix:

```text
[[1389   60]
 [   7   44]]
```

The model identified 44 of the 51 actual failures. The relatively high recall is useful for predictive maintenance, although false alarms remain a limitation.

## 5. Inference and Validation

The project includes:
- A saved XGBoost model and model metadata.
- An inference script that accepts the six raw input features.
- Input validation for missing fields, unsupported machine types, non-numeric values, and infinite values.
- Example valid predictions.

## 6. AWS Cloud Work

AWS Academy was used with the `us-east-1` region and Amazon SageMaker.

The model archive and input data were uploaded to Amazon S3. A SageMaker model resource was created, and a Batch Transform job was submitted to perform predictions on the held-out test inputs.

**Deployment status:** Batch Transform execution and output evaluation are subject to confirmation. The local held-out test evaluation results above are not presented as confirmed cloud deployment results.

## 7. Project Files

- `Cloud_ML_Capstone.ipynb` – model development and evaluation notebook.
- `ai4i2020.csv` – AI4I dataset.
- `inference.py` – input validation and prediction logic.
- `xgboost_model.pkl` – saved trained model.
- `model_info.pkl` – model metadata and feature information.
- `requirements.txt` – Python dependencies.
- `valid_predictions.csv` – example predictions.

## 8. Limitations

The dataset is synthetic and may not represent all real industrial operating conditions. The low proportion of failure records also affects precision. Further testing on real industrial data and additional deployment validation would improve reliability.

## 9. Reproducibility

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

Open `Cloud_ML_Capstone.ipynb` to review the development, training, and evaluation workflow.

## 10. Acknowledgement

Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, DOI: https://doi.org/10.24432/C5HS5C, licensed under CC BY 4.0.
