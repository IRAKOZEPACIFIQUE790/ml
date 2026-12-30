import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

np.random.seed(42)
n = 150

data = pd.DataFrame({
    "attendance": np.random.randint(45, 100, n),
    "study_hours": np.random.randint(1, 25, n),
    "prev_gpa": np.round(np.random.uniform(1.0, 4.0, n), 2),
    "assignments": np.random.randint(30, 100, n),
})


score = (
    0.04 * data["attendance"]
    + 0.12 * data["study_hours"]
    + 1.10 * data["prev_gpa"]
    + 0.03 * data["assignments"]
)
data["passed"] = (score + np.random.normal(0, 1.2, n) > 8.5).astype(int)


data.loc[[3, 17, 42], "attendance"] = np.nan
data.loc[[9, 55], "prev_gpa"] = np.nan
data = pd.concat([data, data.iloc[:2]], ignore_index=True)


print("Rows before cleaning:", len(data))
data = data.drop_duplicates()
data["attendance"] = data["attendance"].fillna(data["attendance"].median())
data["prev_gpa"] = data["prev_gpa"].fillna(data["prev_gpa"].median())
print("Rows after cleaning:", len(data))
print("\nAverage scores by Pass/Fail:")
print(data.groupby("passed").mean().round(2))


X = data[["attendance", "study_hours", "prev_gpa", "assignments"]]
y = data["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LogisticRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, predictions), 2))
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
print("\nReport:\n", classification_report(y_test, predictions, target_names=["Fail", "Pass"]))

# 5. Predict one new student
new_student = pd.DataFrame([[88, 14, 3.2, 82]], columns=X.columns)
result = "Pass" if model.predict(new_student)[0] == 1 else "Fail"
prob = model.predict_proba(new_student)[0][1]
print(f"New student prediction: {result} (Pass probability: {prob:.2f})")
