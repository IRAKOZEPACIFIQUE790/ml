import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Set a seed so we get the same random numbers each time.
np.random.seed(42)
n = 150

# Make a small table with made-up student data.
data = pd.DataFrame({
    "attendance": np.random.randint(45, 100, n),
    "study_hours": np.random.randint(1, 25, n),
    "prev_gpa": np.round(np.random.uniform(1.0, 4.0, n), 2),
    "assignments": np.random.randint(30, 100, n),
})

# Use the student scores to decide if each student passed.
score = (
    0.04 * data["attendance"]
    + 0.12 * data["study_hours"]
    + 1.10 * data["prev_gpa"]
    + 0.03 * data["assignments"]
)
data["passed"] = (score + np.random.normal(0, 1.2, n) > 8.5).astype(int)

# Add missing values and duplicate rows for practice cleaning data.
data.loc[[3, 17, 42], "attendance"] = np.nan
data.loc[[9, 55], "prev_gpa"] = np.nan
data = pd.concat([data, data.iloc[:2]], ignore_index=True)

# Clean the data before using it in the model.
print("Rows before cleaning:", len(data))
data = data.drop_duplicates()
data["attendance"] = data["attendance"].fillna(data["attendance"].median())
data["prev_gpa"] = data["prev_gpa"].fillna(data["prev_gpa"].median())
print("Rows after cleaning:", len(data))
print("\nAverage scores by Pass/Fail:")
print(data.groupby("passed").mean().round(2))

# Choose the columns used for input and the pass/fail answer.
X = data[["attendance", "study_hours", "prev_gpa", "assignments"]]
y = data["passed"]

# Split the data so we can test the model on rows it has not seen.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train a simple logistic regression model.
model = LogisticRegression()
model.fit(X_train, y_train)

# Use the test data to see how good the model is.
predictions = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, predictions), 2))
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
print("\nReport:\n", classification_report(y_test, predictions, target_names=["Fail", "Pass"]))

# Predict whether one new student will pass.
new_student = pd.DataFrame([[88, 14, 3.2, 82]], columns=X.columns)
result = "Pass" if model.predict(new_student)[0] == 1 else "Fail"
prob = model.predict_proba(new_student)[0][1]
print(f"New student prediction: {result} (Pass probability: {prob:.2f})")
