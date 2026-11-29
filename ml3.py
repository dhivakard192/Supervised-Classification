# ============================================================
# TASK 04: SUPERVISED CLASSIFICATION MODELING & TUNING
# Customer Churn Prediction
# ============================================================

# 1. Import Libraries
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report
)

# 2. Load Dataset
df = pd.read_csv("customer-churn-training (1).csv")

print("Dataset Loaded Successfully!")
print(df.head())
print("\nDataset Shape:", df.shape)

# 3. Data Cleaning
df.columns = df.columns.str.strip()
df = df.drop_duplicates()

# Remove duplicate customer IDs
if "customer_id" in df.columns:
    df = df.drop_duplicates(subset=["customer_id"])
    df = df.drop(columns=["customer_id"])

# Clean categorical columns
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].astype("string").str.strip()

# Target column
TARGET = "churned"

if TARGET not in df.columns:
    raise ValueError("Target column 'churned' not found!")

df = df.dropna(subset=[TARGET])

# Convert target to integer
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(int)

# 4. Separate Features and Target
X = df.drop(columns=[TARGET])
y = df[TARGET]

if y.nunique() != 2:
    raise ValueError("Binary classification requires two classes.")

print("\nTarget Distribution:")
print(y.value_counts())

print("\n0 = Customer Retained")
print("1 = Customer Churned")

# 5. Identify Feature Types
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "string", "category", "bool"]
).columns.tolist()

print("\nNumerical Features:", numeric_features)
print("Categorical Features:", categorical_features)

# 6. Data Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 7. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 8. Define Machine Learning Models
models = {
    "Logistic Regression": (
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ),
        {
            "classifier__C": [0.01, 0.1, 1, 10]
        }
    ),

    "Decision Tree": (
        DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        ),
        {
            "classifier__max_depth": [2, 3, 5, None],
            "classifier__min_samples_split": [2, 4]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(
            random_state=42,
            class_weight="balanced"
        ),
        {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__max_depth": [3, 5, None]
        }
    ),

    "Support Vector Machine": (
        SVC(
            probability=True,
            class_weight="balanced",
            random_state=42
        ),
        {
            "classifier__C": [0.1, 1, 10],
            "classifier__kernel": ["linear", "rbf"]
        }
    )
}

# 9. Stratified K-Fold Cross Validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# 10. Hyperparameter Tuning
results = []
trained_models = {}

for name, (model, params) in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=params,
        scoring={
            "f1": "f1",
            "roc_auc": "roc_auc"
        },
        refit="f1",
        cv=cv,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Predictions
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # Evaluation Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_test, y_prob)

    # Store Results
    results.append({
        "Model": name,
        "CV F1 Score": grid_search.best_score_,
        "CV ROC-AUC": grid_search.cv_results_[
            "mean_test_roc_auc"
        ][grid_search.best_index_],
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc,
        "Best Parameters": str(grid_search.best_params_)
    })

    trained_models[name] = best_model

    print("\nBest Parameters:", grid_search.best_params_)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Retained", "Churned"],
        zero_division=0
    ))

# 11. Model Comparison
comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by="CV F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(
    comparison_df[
        [
            "Model",
            "CV F1 Score",
            "CV ROC-AUC",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]
    ].round(4).to_string(index=False)
)

# Create Output Folder
os.makedirs("outputs", exist_ok=True)

# Save Comparison Table
comparison_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

# 12. Select Champion Model
champion_name = comparison_df.iloc[0]["Model"]
champion_model = trained_models[champion_name]

print("\n================================")
print("CHAMPION MODEL:", champion_name)
print("Best CV F1 Score:",
      round(comparison_df.iloc[0]["CV F1 Score"], 4))
print("================================")

# 13. Model Comparison Graph
plt.figure(figsize=(10, 5))

sns.barplot(
    data=comparison_df,
    x="Model",
    y="CV F1 Score"
)

plt.title("Model Comparison - Cross Validation F1 Score")
plt.xlabel("Machine Learning Models")
plt.ylabel("CV F1 Score")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("outputs/model_comparison.png")
plt.show()

# 14. ROC-AUC Curves
plt.figure(figsize=(9, 6))

for name, model in trained_models.items():

    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC-AUC Curves - Model Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig("outputs/roc_curves.png")
plt.show()

# 15. Champion Model Confusion Matrix
champion_predictions = champion_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    champion_predictions,
    labels=[0, 1]
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Retained", "Churned"],
    yticklabels=["Retained", "Churned"]
)

plt.title(f"Confusion Matrix - {champion_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# 16. Save Champion Model
joblib.dump(
    champion_model,
    "outputs/champion_churn_model.pkl"
)

print("\nChampion Model Saved Successfully!")

# 17. Final Summary
print("\n========== FINAL SUMMARY ==========")

print("Dataset: Customer Churn")
print("Total Models Trained:", len(models))
print("Champion Model:", champion_name)

print("\nGenerated Files:")
print("1. outputs/model_comparison.csv")
print("2. outputs/model_comparison.png")
print("3. outputs/roc_curves.png")
print("4. outputs/confusion_matrix.png")
print("5. outputs/champion_churn_model.pkl")

print("\nTASK 04 COMPLETED SUCCESSFULLY!")
