# Supervised-Classification


📌 Project Overview

This project focuses on predicting customer churn using Supervised Machine Learning algorithms. It compares multiple classification models and identifies the best-performing model through hyperparameter tuning.

🎯 Objectives

- Perform data cleaning and preprocessing.
- Build classification models.
- Apply Stratified K-Fold Cross Validation.
- Optimize models using GridSearchCV.
- Compare model performance.
- Select and save the best model.

🤖 Machine Learning Algorithms

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

📊 Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

📁 Project Structure

Customer-Churn-Prediction/
│
├── customer-churn-training (1).csv
├── task04.py
├── README.md
│
└── outputs/
    ├── model_comparison.csv
    ├── model_comparison.png
    ├── roc_curves.png
    ├── confusion_matrix.png
    └── champion_churn_model.pkl

▶️ How to Run

Install the required libraries:

pip install pandas numpy matplotlib seaborn scikit-learn joblib

Run the Python program:

python task04.py

📈 Expected Outcome

Compare four machine learning classification algorithms, identify the champion model based on cross-validation F1 score, and save the trained model.

