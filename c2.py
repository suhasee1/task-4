import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("heart.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==================================================
# TASK 1: Train Decision Tree and Visualize
# ==================================================

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, y_pred_dt)

print("\nDecision Tree Accuracy:", dt_accuracy)

# Visualize Tree
plt.figure(figsize=(20,10))
plot_tree(
    dt,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True,
    fontsize=8
)
plt.title("Decision Tree")
plt.show()

# ==================================================
# TASK 2: Analyze Overfitting
# ==================================================

train_acc = dt.score(X_train, y_train)
test_acc = dt.score(X_test, y_test)

print("\nOverfitting Analysis")
print("Training Accuracy:", train_acc)
print("Testing Accuracy :", test_acc)

# Control Tree Depth
dt_limited = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

dt_limited.fit(X_train, y_train)

print("\nControlled Depth Tree")
print("Training Accuracy:",
      dt_limited.score(X_train, y_train))

print("Testing Accuracy:",
      dt_limited.score(X_test, y_test))

# ==================================================
# TASK 3: Random Forest and Compare Accuracy
# ==================================================

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("\nRandom Forest Accuracy:", rf_accuracy)

print("\nComparison")
print("Decision Tree :", dt_accuracy)
print("Random Forest :", rf_accuracy)

# ==================================================
# TASK 4: Feature Importance
# ==================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importances")
print(importance)

# Plot Feature Importance
plt.figure(figsize=(10,6))
plt.barh(
    importance["Feature"],
    importance["Importance"]
)
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.show()

# ==================================================
# TASK 5: Cross Validation
# ==================================================

from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    rf,
    X,
    y,
    cv=5
)

print("\nCross Validation Scores:")
print(scores)

print("\nAverage CV Accuracy:")
print(scores.mean())
