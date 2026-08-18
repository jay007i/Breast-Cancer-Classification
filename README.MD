# 🩺 Breast Cancer Classification using Random Forest

A Machine Learning classification project that uses **Random Forest Classifier** to predict whether a breast tumor is **Benign (B)** or **Malignant (M)** based on numerical characteristics of cell nuclei.

This project is primarily designed as a **learning project** to understand Decision Trees, Random Forest, ensemble learning, variance reduction, preprocessing, model evaluation, and hyperparameter tuning.

---

## 📌 Table of Contents

* [Project Overview](#-project-overview)
* [Problem Statement](#-problem-statement)
* [Dataset](#-dataset)
* [Dataset Features](#-dataset-features)
* [Target Variable](#-target-variable)
* [Exploratory Data Analysis](#-exploratory-data-analysis)
* [Data Preprocessing](#-data-preprocessing)
* [Why Feature Scaling Is Not Required](#-why-feature-scaling-is-not-required)
* [Train-Test Split](#-train-test-split)
* [Decision Tree](#-decision-tree)
* [Why Random Forest](#-why-random-forest)
* [How Random Forest Works](#-how-random-forest-works)
* [Variance Reduction](#-variance-reduction)
* [Random Forest Hyperparameters](#-random-forest-hyperparameters)
* [Model Evaluation](#-model-evaluation)
* [Project Workflow](#-project-workflow)
* [Project Structure](#-project-structure)
* [Technologies Used](#-technologies-used)
* [Installation](#-installation)
* [How to Run](#-how-to-run)
* [Learning Experiments](#-learning-experiments)
* [Key Learnings](#-key-learnings)
* [Future Improvements](#-future-improvements)
* [Conclusion](#-conclusion)
* [Author](#-author)

---

# 🎯 Project Overview

The objective of this project is to build a binary classification model that predicts whether a breast tumor is:

* **Benign (B)**
* **Malignant (M)**

The project uses the **Random Forest Classification algorithm** from Scikit-learn.

The main focus is not simply achieving high accuracy, but understanding:

* Why Decision Trees can overfit
* What variance means in Machine Learning
* How Random Forest reduces variance
* How Bootstrap Sampling works
* How Random Feature Selection creates diverse trees
* How multiple trees make a final classification
* How Random Forest hyperparameters affect model complexity
* How to evaluate a classification model properly

---

# 🧠 Problem Statement

Given numerical measurements describing characteristics of cell nuclei, predict whether the tumor is benign or malignant.

The problem can be represented as:

```text
30 Numerical Features
        ↓
Machine Learning Model
        ↓
Random Forest Classifier
        ↓
       / \
      /   \
   Benign Malignant
      B       M
```

This is a **supervised binary classification problem** because:

* We have input features `X`
* We have a known target `y`
* The target contains two classes

---

# 📊 Dataset

The dataset contains:

* **569 observations**
* **32 columns**
* **30 numerical input features**
* **1 target column**
* **1 identifier column**

The dataset contains measurements describing characteristics of cell nuclei.

### Dataset columns

```text
id
diagnosis

radius_mean
texture_mean
perimeter_mean
area_mean
smoothness_mean
compactness_mean
concavity_mean
concave points_mean
symmetry_mean
fractal_dimension_mean

radius_se
texture_se
perimeter_se
area_se
smoothness_se
compactness_se
concavity_se
concave points_se
symmetry_se
fractal_dimension_se

radius_worst
texture_worst
perimeter_worst
area_worst
smoothness_worst
compactness_worst
concavity_worst
concave points_worst
symmetry_worst
fractal_dimension_worst
```

---

# 🔎 Dataset Features

The dataset contains several groups of measurements.

## Mean Features

Examples:

```text
radius_mean
texture_mean
perimeter_mean
area_mean
```

These represent average measurements.

## Standard Error Features

Examples:

```text
radius_se
texture_se
perimeter_se
area_se
```

These represent standard-error-related measurements.

## Worst Features

Examples:

```text
radius_worst
texture_worst
perimeter_worst
area_worst
```

These represent the largest/worst measurements for the corresponding characteristic.

---

# 🎯 Target Variable

The target column is:

```text
diagnosis
```

It contains two classes:

```text
B → Benign
M → Malignant
```

For Machine Learning, the target is encoded numerically:

```text
B → 0
M → 1
```

This is target preprocessing rather than feature engineering.

Example:

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

y = encoder.fit_transform(y)
```

The original class names can be recovered using:

```python
encoder.classes_
```

---

# 🔍 Exploratory Data Analysis

Before training the model, the dataset is explored to understand its structure and quality.

Important checks include:

### Dataset shape

```python
df.shape
```

Expected:

```text
(569, 32)
```

### Data types

```python
df.info()
```

### Missing values

```python
df.isnull().sum()
```

The dataset contains **no missing/null values**, so missing-value imputation is not required.

### Duplicate rows

```python
df.duplicated().sum()
```

### Target distribution

```python
df["diagnosis"].value_counts()
```

The class distribution can also be visualized using a count plot.

---

# 🧹 Data Preprocessing

The following preprocessing steps are performed.

## 1. Remove the ID column

The `id` column is an identifier rather than a meaningful predictive feature.

Therefore:

```python
df = df.drop(columns=["id"])
```

The model should not learn patterns from arbitrary identifiers.

For example, a tree could theoretically create a split such as:

```text
id < 90000000
```

but this does not represent a meaningful medical relationship.

---

## 2. Separate Features and Target

```python
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]
```

After this:

```text
X → 30 numerical features
y → diagnosis
```

---

## 3. Encode the Target

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

y = encoder.fit_transform(y)
```

The target becomes:

```text
B → 0
M → 1
```

---

# ⚖️ Why Feature Scaling Is Not Required

One important observation in this project is that **Random Forest does not generally require feature scaling**.

For example, the dataset contains features with very different numerical ranges:

```text
radius
area
perimeter
smoothness
```

Their scales are different.

However, Random Forest is based on **Decision Trees**, and Decision Trees make decisions using threshold-based splits.

For example:

```text
radius_mean < 14.5
```

or:

```text
area_mean < 600
```

The tree is primarily concerned with how observations are separated by thresholds, not with Euclidean distance between observations.

Therefore, techniques such as:

```python
StandardScaler()
```

or:

```python
MinMaxScaler()
```

are generally unnecessary for Random Forest.

---

## Algorithms Where Scaling Is More Important

Feature scaling is generally more relevant for algorithms such as:

* K-Nearest Neighbors
* Support Vector Machines
* Logistic Regression
* Neural Networks
* Gradient-based optimization algorithms

Tree-based algorithms such as:

* Decision Tree
* Random Forest
* Gradient Boosted Trees

generally do not require feature scaling.

---

# ✂️ Train-Test Split

The dataset is divided into training and testing sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The split is approximately:

```text
Total Dataset
    |
    +----------------------+
    |                      |
    ↓                      ↓
Training 80%           Testing 20%
    |                      |
    ↓                      ↓
~455 samples          ~114 samples
```

---

## Why `stratify=y`?

This is a classification problem, so we want the training and testing datasets to maintain approximately the same class distribution.

```python
stratify=y
```

helps preserve the proportion of the classes in both datasets.

---

## Why `random_state=42`?

The split is random.

Using:

```python
random_state=42
```

makes the result reproducible.

The number `42` is not mathematically special. It is simply a fixed random seed.

---

# 🌳 Decision Tree

Before understanding Random Forest, it is important to understand the Decision Tree.

A Decision Tree repeatedly asks questions about the features.

For example:

```text
             radius_mean < 14.5?
                  /       \
                Yes        No
                /           \
          Benign?        Malignant?
```

A tree continues splitting the data until it reaches leaf nodes.

---

# ⚠️ Decision Tree and Overfitting

A Decision Tree can become very deep and learn extremely specific patterns from the training dataset.

For example:

```text
Training Data
      ↓
Deep Decision Tree
      ↓
Learns very specific patterns
      ↓
Very low training error
      ↓
Poor generalization
      ↓
Overfitting
```

This behavior is closely related to **high variance**.

A small change in the training dataset can sometimes produce a significantly different tree.

---

# 🌲 Why Random Forest?

Random Forest is an **ensemble learning algorithm**.

Instead of relying on one Decision Tree, Random Forest creates many Decision Trees and combines their predictions.

```text
                 Training Data
                      |
       +--------------+--------------+
       |              |              |
       ↓              ↓              ↓
    Tree 1          Tree 2          Tree 3
       |              |              |
       ↓              ↓              ↓
    Tree 4          Tree 5          ...
       |
       ↓
Combine Predictions
       ↓
Majority Voting
       ↓
Final Prediction
```

The main idea is:

> Many different trees can produce a more stable prediction than one individual tree.

---

# 🔀 How Random Forest Creates Different Trees

Random Forest mainly introduces randomness in two important ways.

## 1. Bootstrap Sampling

Each Decision Tree is trained using a randomly sampled dataset.

Conceptually:

```text
Original Dataset
       |
       +------ Random Sample → Tree 1
       |
       +------ Random Sample → Tree 2
       |
       +------ Random Sample → Tree 3
       |
       +------ Random Sample → Tree 4
```

Therefore, the trees are trained on different samples.

---

## 2. Random Feature Selection

Random Forest also considers a random subset of features when searching for splits.

For example:

```text
30 total features
       ↓
Random subset of features
       ↓
Find best split
```

This helps make the trees different from each other.

---

# 🗳️ Majority Voting

For classification, each tree produces a class prediction.

Example:

```text
Tree 1 → Malignant
Tree 2 → Benign
Tree 3 → Malignant
Tree 4 → Malignant
Tree 5 → Benign
```

Votes:

```text
Malignant → 3
Benign    → 2
```

Therefore:

```text
Final Prediction → Malignant
```

This is called **majority voting**.

---

# 📉 Variance Reduction

Variance is an important statistical concept behind Random Forest.

In Machine Learning, high variance means that a model's predictions can change significantly when the training data changes.

A single Decision Tree can have relatively high variance.

Random Forest reduces this instability by averaging/voting across multiple trees.

Conceptually:

```text
One Decision Tree
       ↓
High sensitivity to training data
       ↓
Higher variance


Many Different Trees
       ↓
Combine predictions
       ↓
Errors can partially cancel
       ↓
More stable prediction
       ↓
Lower variance
```

For independent models with variance `σ²`, the simplified variance of their average can be expressed as:

```text
Variance of Average = σ² / M
```

where:

* `σ²` = variance of an individual model
* `M` = number of models

In practice, Random Forest trees are not completely independent, so tree correlation also matters.

This is one reason Random Forest tries to create **diverse trees**.

---

# ⚙️ Random Forest Hyperparameters

The project investigates important Random Forest hyperparameters.

---

## `n_estimators`

Controls the number of Decision Trees.

Example:

```python
RandomForestClassifier(
    n_estimators=100
)
```

Conceptually:

```text
n_estimators = 10
    ↓
10 trees

n_estimators = 100
    ↓
100 trees

n_estimators = 500
    ↓
500 trees
```

Increasing the number of trees can improve stability, although it also increases computational cost.

---

# `max_depth`

Controls the maximum depth of each Decision Tree.

Example:

```python
RandomForestClassifier(
    max_depth=10
)
```

Lower depth:

```text
Simpler trees
↓
Lower complexity
↓
Potentially lower variance
```

Very large depth:

```text
More complex trees
↓
Potentially higher variance
↓
Potentially more overfitting
```

---

# `min_samples_split`

Specifies the minimum number of samples required for a node to split.

Example:

```python
RandomForestClassifier(
    min_samples_split=10
)
```

If a node contains fewer than 10 samples, it cannot split further.

Conceptually:

```text
Node = 20 samples
20 >= 10
↓
Can split


Node = 7 samples
7 < 10
↓
Cannot split
```

Increasing this value restricts tree growth.

---

# `min_samples_leaf`

Specifies the minimum number of samples required in a leaf.

Example:

```python
RandomForestClassifier(
    min_samples_leaf=5
)
```

Suppose a proposed split produces:

```text
15 samples | 5 samples
```

This is allowed.

But:

```text
19 samples | 1 sample
```

would not be allowed when:

```text
min_samples_leaf=5
```

because one child contains fewer than 5 samples.

---

# `max_features`

Controls how many features are considered when searching for a split.

For classification, a common choice is:

```python
max_features="sqrt"
```

This encourages diversity among the trees.

Instead of every tree always considering all 30 features, different trees/splits consider subsets of features.

---

# 🧪 Model Training

The Random Forest classifier can be created using:

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)
```

Predictions are then generated using:

```python
y_pred = model.predict(X_test)
```

---

# 📈 Model Evaluation

Several evaluation metrics are used instead of relying only on accuracy.

## Accuracy

Measures the proportion of correctly classified observations.

```text
Accuracy =
Correct Predictions / Total Predictions
```

---

## Precision

Precision answers:

> Of the observations predicted as positive, how many were actually positive?

```text
Precision =
TP / (TP + FP)
```

---

## Recall

Recall answers:

> Of all actual positive observations, how many did the model correctly identify?

```text
Recall =
TP / (TP + FN)
```

---

## F1 Score

F1 Score combines precision and recall.

```text
F1 =
2 × Precision × Recall
-----------------------
Precision + Recall
```

---

## Confusion Matrix

The confusion matrix provides a detailed breakdown of predictions.

```text
                  Predicted
                0          1

Actual 0       TN         FP
Actual 1       FN         TP
```

Where:

* `TN` = True Negative
* `FP` = False Positive
* `FN` = False Negative
* `TP` = True Positive

---

# 📊 Classification Report

Scikit-learn provides several classification metrics through:

```python
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))
```

This displays:

* Precision
* Recall
* F1-score
* Support

---

# 🔲 Confusion Matrix Visualization

Example:

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
```

---

# 📈 ROC-AUC

The model can also be evaluated using ROC-AUC.

Instead of only using the final predicted class, the model can provide probabilities:

```python
y_prob = model.predict_proba(X_test)[:, 1]
```

Then ROC-AUC can be calculated:

```python
from sklearn.metrics import roc_auc_score

auc = roc_auc_score(y_test, y_prob)

print("ROC-AUC:", auc)
```

---

# 🔬 Feature Importance

Random Forest can provide an estimate of feature importance.

```python
importance = model.feature_importances_
```

The importance values can be associated with the feature names:

```python
feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)
```

This helps answer:

> Which features were most useful to the Random Forest when making predictions?

Important features can then be visualized using a bar chart.

---

# 🔄 Decision Tree vs Random Forest

One of the main experiments in this project is comparing a single Decision Tree with Random Forest.

```text
                 Decision Tree       Random Forest

Number of Trees       1                  Many
Variance             Higher              Lower
Stability            Lower               Higher
Overfitting          More likely         Reduced
Prediction           One tree            Ensemble
```

The goal is not to assume that Random Forest is always better, but to experimentally observe how ensemble learning affects performance and generalization.

---

# 🧪 Learning Experiments

This project is designed to experiment with different hyperparameters.

## Experiment 1 — Number of Trees

Test:

```text
n_estimators = 10
n_estimators = 50
n_estimators = 100
n_estimators = 200
n_estimators = 500
```

Observe:

* Training performance
* Test performance
* Stability
* Training time

---

## Experiment 2 — Maximum Depth

Test:

```text
max_depth = 3
max_depth = 5
max_depth = 10
max_depth = 20
max_depth = None
```

Observe how tree depth affects:

* Model complexity
* Training performance
* Test performance
* Overfitting

---

## Experiment 3 — Minimum Samples Split

Test:

```text
min_samples_split = 2
min_samples_split = 5
min_samples_split = 10
min_samples_split = 20
```

Observe how restricting node splitting affects the model.

---

## Experiment 4 — Minimum Samples Leaf

Test:

```text
min_samples_leaf = 1
min_samples_leaf = 2
min_samples_leaf = 5
min_samples_leaf = 10
min_samples_leaf = 20
```

Observe how requiring larger leaves changes model complexity and generalization.

---

## Experiment 5 — Feature Selection

Experiment with:

```text
max_features="sqrt"
max_features="log2"
max_features=None
```

Observe how the amount of feature randomness affects the model.

---

# 🔍 Main Machine Learning Concepts

This project connects several important Machine Learning concepts.

### Supervised Learning

The model learns from labeled examples.

```text
Features + Known Target
          ↓
       Training
          ↓
       Prediction
```

### Classification

The target consists of discrete classes:

```text
Benign
Malignant
```

### Decision Trees

A tree makes predictions using sequential feature-based decisions.

### Ensemble Learning

Multiple models are combined to produce a stronger prediction.

### Bagging

Random Forest uses bootstrap samples to train different trees.

### Variance Reduction

Combining predictions from multiple diverse trees can reduce prediction instability.

### Overfitting

A model becomes too specialized to the training data.

### Hyperparameter Tuning

Model parameters are adjusted to find a good balance between complexity and generalization.

---

# 🔄 Complete Project Workflow

```text
                Dataset
                   ↓
             Data Inspection
                   ↓
             Missing Values
                   ↓
             Duplicate Check
                   ↓
              Remove ID
                   ↓
          Separate X and y
                   ↓
          Encode Target
                   ↓
           Train/Test Split
                   ↓
       ┌───────────┴───────────┐
       ↓                       ↓
 Decision Tree           Random Forest
       ↓                       ↓
       └───────────┬───────────┘
                   ↓
             Predictions
                   ↓
             Evaluation
                   ↓
        Confusion Matrix
                   ↓
         Precision / Recall
                   ↓
             F1 / ROC-AUC
                   ↓
          Feature Importance
                   ↓
        Hyperparameter Tuning
                   ↓
            Final Model
```

---

# 📁 Project Structure

```text
breast-cancer-random-forest-classification/
│
├── data/
│   └── breast-cancer.csv
│
├── notebook/
│   └── Random_Forest_Classification.ipynb
│
├── .gitignore
│
├── README.md
│
└── requirements.txt
```

---

# 🛠️ Technologies Used

### Programming Language

* Python

### Data Manipulation

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-learn

### Development Environment

* Jupyter Notebook
* Visual Studio Code
* Git
* GitHub

---

# 📦 Installation

Clone the repository:

```bash
git clone https://github.com/jay007i/breast-cancer-random-forest-classification.git
```

Navigate into the project:

```bash
cd breast-cancer-random-forest-classification
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Activate the environment on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶️ How to Run

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebook/Random_Forest_Classification.ipynb
```

Run the notebook cells sequentially.

---

# 📋 Requirements

The project requires the following Python libraries:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

They can be installed using:

```bash
pip install -r requirements.txt
```

---

# 🎓 Learning Objectives

The primary purpose of this project is to understand the algorithm rather than simply use a library function.

By completing this project, the following concepts should be understood:

### Before Random Forest

```text
Decision Tree
↓
Tree Splitting
↓
Gini Impurity
↓
Information Gain
↓
Overfitting
↓
Variance
```

### Random Forest

```text
Bootstrap Sampling
↓
Random Feature Selection
↓
Multiple Decision Trees
↓
Majority Voting
↓
Variance Reduction
↓
Better Generalization
```

### Model Control

```text
max_depth
min_samples_split
min_samples_leaf
max_features
n_estimators
```

### Evaluation

```text
Accuracy
Precision
Recall
F1 Score
Confusion Matrix
ROC-AUC
```

---

# 🚀 Future Improvements

The project can be extended with:

* Cross-validation
* GridSearchCV
* RandomizedSearchCV
* Hyperparameter optimization
* Feature selection
* Permutation feature importance
* ROC curve visualization
* Precision-Recall curve
* Decision Tree vs Random Forest comparison
* Logistic Regression comparison
* Support Vector Machine comparison
* Model persistence using Joblib
* Streamlit deployment
* Flask API
* Dockerization
* Model monitoring

---

# ⚠️ Important Disclaimer

This project is created for **educational and Machine Learning practice purposes**.

The model should **not** be used as a medical diagnostic system or as a substitute for professional medical evaluation.

---

# 🏁 Conclusion

This project demonstrates how a Random Forest Classifier can be used for binary classification and provides a practical way to understand ensemble learning.

The most important learning concept is:

```text
Single Decision Tree
        ↓
Can have high variance
        ↓
Can overfit
        ↓
Create many different trees
        ↓
Bootstrap Sampling
+
Random Feature Selection
        ↓
Combine predictions
        ↓
Majority Voting
        ↓
More stable predictions
        ↓
Random Forest
```

The project focuses on understanding **why Random Forest works**, how its hyperparameters control model complexity, and how its performance can be evaluated using multiple classification metrics.

---

# 👨‍💻 Author

**Jay Kumbhani**

Machine Learning / Data Science Learning Project

GitHub: [@jay007i](https://github.com/jay007i)

---

## ⭐ If you found this project useful

Feel free to explore the repository, experiment with different Random Forest hyperparameters, and improve the model.
