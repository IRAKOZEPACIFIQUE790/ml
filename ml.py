import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Set a seed so we get the same example data each time.
np.random.seed(42)

# Create a simple table of student information.
data = pd.DataFrame({
    "attendance": np.random.randint(45, 100, 150),
    "study_hours": np.random.randint(1, 25, 150),
    "previous_gpa": np.round(np.random.uniform(1.0, 4.0, 150), 2),
    "assignment_score": np.random.randint(30, 100, 150),
})

# Use a simple rule to decide whether a student passed.
data["passed"] = 0

for index in range(len(data)):
    score = (
        data.loc[index, "attendance"] * 0.04
        + data.loc[index, "study_hours"] * 0.12
        + data.loc[index, "previous_gpa"] * 1.10
        + data.loc[index, "assignment_score"] * 0.03
    )

    if score > 8.5:
        data.loc[index, "passed"] = 1

# Choose the information used to predict pass or fail.
X = data[["attendance", "study_hours", "previous_gpa", "assignment_score"]]
y = data["passed"]

# Keep 20% of the data for testing.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model.
model = LogisticRegression()
model.fit(X_train, y_train)

# Check the model's accuracy.
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("Model accuracy:", round(accuracy * 100, 1), "%")

# Predict whether a new student will pass.
new_student = pd.DataFrame({
    "attendance": [88],
    "study_hours": [14],
    "previous_gpa": [3.2],
    "assignment_score": [82],
})

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("New student prediction: Pass")
else:
    print("New student prediction: Fail")
