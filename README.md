# Broiler Disease Prediction Using Support Vector Machine (SVM)

## Project Overview

This project uses Machine Learning to predict whether a broiler chicken is diseased or not based on health-related features.
A Support Vector Machine (SVM) classifier was trained on a balanced dataset after preprocessing and feature scaling.

The goal of the project is to demonstrate the complete machine learning workflow, from data preprocessing to model evaluation 
and prediction.

---

## Dataset Information

The dataset contains health information about broiler chickens.

### Features

| Feature     | Description                  |
| ----------- | ---------------------------- |
| Age         | Age of the bird              |
| Weight      | Weight of the bird           |
| Feed Intake | Amount of feed consumed      |
| Temperature | Body temperature of the bird |

### Target Variable

| Value | Meaning      |
| ----- | ------------ |
| 0     | Not Diseased |
| 1     | Diseased     |

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## Machine Learning Workflow

```text
Data Collection
       ↓
Data Exploration
       ↓
Class Balancing
       ↓
Data Cleaning
       ↓
Exploratory Data Analysis
       ↓
Feature Selection
       ↓
Train-Test Split
       ↓
Data Standardization
       ↓
SVM Model Training
       ↓
Model Evaluation
       ↓
Prediction
```

---

## Data Preprocessing

### 1. Handling Class Imbalance

The dataset contained an imbalance between diseased and non-diseased birds.

To address this:

* The majority class (Disease = 0) was randomly sampled.
* The minority class (Disease = 1) was retained.
* Both classes were combined to create a balanced dataset.

### 2. Data Cleaning

The `Bird_ID` column was removed because it does not contribute to disease prediction.

### 3. Missing Values Check

Missing values were checked using:

```python
dataset.isnull().sum()
```

---

## Exploratory Data Analysis (EDA)

A correlation heatmap was generated using Seaborn to visualize relationships between variables.

```python
sns.heatmap(balanced_dataset.corr(), annot=True, cmap="coolwarm")
```

---

## Feature Selection

### Independent Variables (X)

All predictor variables except the target column.

```python
x = balanced_dataset.drop(columns=["Disease"])
```

### Target Variable (Y)

```python
y = balanced_dataset["Disease"]
```

---

## Train-Test Split

The dataset was divided into:

* 80% Training Data
* 20% Testing Data

```python
train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

---

## Feature Scaling

Standardization was performed using `StandardScaler`.

```python
scaler = StandardScaler()

X_train = scaler.fit_transform(x_train)
X_test = scaler.transform(x_test)
```

This ensures that all features are on the same scale, which improves SVM performance.

---

## Model Training

A linear Support Vector Machine classifier was used.

```python
classifier = svm.SVC(kernel="linear")

classifier.fit(X_train, y_train)
```

---

## Model Evaluation

The model was evaluated using:

### Accuracy Score

```python
accuracy_score()
```

### Confusion Matrix

```python
confusion_matrix()
```

### Classification Report

```python
classification_report()
```

Metrics obtained include:

* Accuracy
* Precision
* Recall
* F1-Score

---

## Prediction on New Data

A sample bird record was used for prediction.

```python
input_df = pd.DataFrame(
    [[7, 3.6, 146, 41]],
    columns=x.columns
)
```

The input data was standardized and passed into the trained model.

```python
prediction = classifier.predict(standardized_data)
```

Output:

```text
Diseased
```

or

```text
Not Diseased
```

---

## Project Structure

```text
Broiler-Disease-Prediction/
│
├── broiler.csv
├── broiler_disease_prediction.py
├── README.md
│
└── outputs/
    ├── correlation_heatmap.png
    ├── confusion_matrix.png
    └── model_results.txt
```

---

## Strengths of the Project

* Handles class imbalance
* Includes data cleaning and preprocessing
* Applies feature scaling correctly
* Uses SVM for classification
* Evaluates model performance using multiple metrics
* Supports prediction on new data

---

## Future Improvements

* Hyperparameter tuning using GridSearchCV
* Cross-validation
* Comparison with Logistic Regression
* Comparison with Random Forest
* Testing different SVM kernels (RBF, Polynomial, Sigmoid)

---

## Conclusion

This project demonstrates how Support Vector Machine (SVM) can be applied to broiler disease prediction. Through data balancing,
preprocessing, standardization, model training, and evaluation, the system is capable of classifying broiler chickens as diseased
or not diseased based on their health characteristics.

The project serves as a practical example of a complete machine learning classification workflow using Python and Scikit-learn.
