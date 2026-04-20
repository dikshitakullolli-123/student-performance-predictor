import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error

# ---- Dataset ----
data = {
    'Hours': [1,2,3,4,5,6,7,8,2,3],
    'Sleep': [6,7,6,8,7,7,8,6,6,7],
    'Attendance': [50,60,65,70,75,80,85,90,55,60],
    'Score': [35,40,50,55,65,70,80,85,45,50]
}

df = pd.DataFrame(data)

# ---- Regression ----
X = df[['Hours','Sleep','Attendance']]
y_score = df['Score']

X_train, X_test, y_train, y_test = train_test_split(
    X, y_score, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

pred_score = reg_model.predict(X_test)

print("MSE:", mean_squared_error(y_test, pred_score))

# ---- Classification ----
df['Pass'] = df['Score'].apply(lambda x: 1 if x >= 50 else 0)

y_class = df['Pass']

X_train, X_test, y_train, y_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

clf_model = LogisticRegression(max_iter=200)
clf_model.fit(X_train, y_train)

pred_class = clf_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred_class))

# ---- Custom Input ----
sample = pd.DataFrame([[5,7,75]],
                      columns=['Hours','Sleep','Attendance'])

score_pred = reg_model.predict(sample)
pass_pred = clf_model.predict(sample)

print("Predicted Score:", score_pred[0])
print("Result:", "Pass" if pass_pred[0] == 1 else "Fail")