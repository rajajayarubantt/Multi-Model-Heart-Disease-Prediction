# Heart Disease Prediction

A machine learning project that predicts heart disease using clinical features. The model is trained on the [Heart Disease Classification dataset](https://www.kaggle.com/datasets/sushant097/heart-disease-classification) from Kaggle.

---

## Dataset

**Source:** `/kaggle/input/datasets/sushant097/heart-disease-classification/heart-disease.csv`

**Shape:** 303 rows × 14 columns (302 after duplicate removal)

### Features

| Column | Description |
|--------|-------------|
| `age` | Age in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type: 0=Typical angina, 1=Atypical angina, 2=Non-anginal pain, 3=Asymptomatic |
| `trestbps` | Resting blood pressure (mm Hg); >130–140 is a concern |
| `chol` | Serum cholesterol (mg/dl); >200 is a concern |
| `fbs` | Fasting blood sugar >120 mg/dl (1=true, 0=false); >126 signals diabetes |
| `restecg` | Resting ECG results: 0=Normal, 1=ST-T wave abnormality, 2=Left ventricular hypertrophy |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1=yes, 0=no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of peak exercise ST segment: 0=Upsloping, 1=Flatsloping, 2=Downsloping |
| `ca` | Number of major vessels (0–3) colored by fluoroscopy |
| `thal` | Thalium stress result: 0/1/3=Normal, 6=Fixed defect, 7=Reversable defect |
| `target` | **Target variable** — has disease (1) or not (0) |

---

## Project Structure

```
HeartDiseasePrediction/
├── data/
│   └── heart-disease.csv       # Raw dataset
├── artifacts/
│   └── model.pkl               # Saved trained model
├── eda.ipynb                   # Exploratory Data Analysis notebook
├── train.ipynb                 # Model training notebook
├── README.md
├── LICENSE
└── .gitignore
```

---

## Process Overview

### 1. Exploratory Data Analysis (`eda.ipynb`)

#### 1.1 Data Loading
- Loaded `heart-disease.csv` into a Pandas DataFrame.

#### 1.2 Data Quality Checks
- **Missing Values:** No missing values found in any column.
- **Duplicates:** 1 duplicate row found and removed → final dataset has **302 rows**.
- **Data Types:** 13 `int64` columns and 1 `float64` column (`oldpeak`).
- **Unique Values:** Verified categorical and continuous ranges per feature.

#### 1.3 Statistical Summary
- Age ranges from 29 to 77 (mean ≈ 54.4).
- Cholesterol ranges from 126 to 564 (mean ≈ 246.5).
- ~54.3% of patients have heart disease (target = 1).

#### 1.4 Visualizations
- **Histogram & KDE:** Distribution of age, split by target class.
- **Boxplots:** Identified outliers in `age`, `trestbps`, `chol`, `thalach`, and `oldpeak`.
- **Correlation Heatmap:** Before and after scaling.

---

### 2. Model Training (`train.ipynb`)

#### 2.1 Data Preprocessing
- **Outlier Removal:** Applied IQR clipping to: `age`, `trestbps`, `chol`, `thalach`, `oldpeak`.
- **Feature Scaling:** Applied `StandardScaler` to the same five continuous columns.

#### 2.2 Train/Test Split
- Features (`X`): All columns except `target`.
- Target (`y`): `target` column.

#### 2.3 Models Evaluated
The following classifiers were trained and compared:

| Model | Notes |
|-------|-------|
| Logistic Regression | Baseline linear model |
| K-Nearest Neighbors | Instance-based learning |
| Decision Tree | Tree-based single model |
| Random Forest | Ensemble of decision trees |
| AdaBoost | Boosting ensemble |
| XGBoost | Gradient boosting |
| **CatBoost** | **Best performing model** |

Hyperparameter tuning was performed using `GridSearchCV`.

#### 2.4 Evaluation Metrics
Models were evaluated on:
- Accuracy
- Precision & Recall
- F1 Score
- ROC-AUC

#### 2.5 Best Model & Saving
- **CatBoost** achieved the best performance.
- The final model was serialized and saved as `artifacts/model.pkl` using `pickle`.

---

## Output

The saved model (`artifacts/model.pkl`) can be loaded and used for inference:

```python
import pickle

with open("artifacts/model.pkl", "rb") as f:
    model = pickle.load(f)

# Example prediction (after same preprocessing steps)
prediction = model.predict(X_new)
```

---

## Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
catboost
```

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
