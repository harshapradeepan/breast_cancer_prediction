# Breast Cancer Prediction

A neural network that classifies breast tumours as **benign** or **malignant**, built with TensorFlow/Keras.

## Dataset

- **File:** `breast_cancer_data.csv`
- **Size:** 569 samples, 30 numeric features
- **Classes:** 357 benign (62.7%), 212 malignant (37.3%)

## Workflow

1. Load the data and drop the `id` and `Unnamed: 32` columns
2. Encode the diagnosis (B = 0, M = 1)
3. Split 60% train, 20% validation, 20% test (stratified)
4. Scale features with `StandardScaler`, fitted on training data only
5. Train the network with early stopping
6. Evaluate on the test set

## Model

| Layer | Units | Activation |
|---|---|---|
| Input | 30 features | |
| Dense | 16 | ReLU |
| Dense | 8 | ReLU |
| Output | 1 | Sigmoid |

Adam optimizer (learning rate 0.001), binary cross-entropy loss, batch size 32, up to 100 epochs.

## Results (114 test samples)

| Metric | Value |
|---|---|
| Accuracy | 96.5% |
| Loss | 0.096 |
| Malignant precision | 0.97 |
| Malignant recall | 0.93 |
| Malignant F1-score | 0.95 |

The notebook also plots training curves, a confusion matrix and a ROC curve.

## How to run

```bash
pip install numpy pandas matplotlib tensorflow scikit-learn joblib
jupyter notebook breast_cancer_prediction.ipynb
```

Keep `breast_cancer_data.csv` in the same folder as the notebook. In Colab, upload the CSV before running.

## Saved files

- `breast_cancer_model.keras`: trained model
- `scaler.joblib`: fitted scaler, needed for new predictions

## Disclaimer

This is a learning project and is not for medical diagnosis.

## Author

Harsha K P ([harshapradeepan](https://github.com/harshapradeepan))
