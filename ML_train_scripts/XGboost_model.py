################################
#  XGBoost Classifier          #
################################
# Tiago Francisco, Giovana Ramon, Lucas Soares, Othon Winter
# Data: 07/2025
# Python3
# Read me: This code trains the best-performing XGBoost model to predict the dynamical regime from the initial conditions on the PSS map.
# Legend:
# chaos: chaotic class
# open: circulation class
# close: resonant class

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import seaborn as sns
import joblib

from matplotlib.colors import ListedColormap, BoundaryNorm
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import RobustScaler

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
df = pd.read_csv("dataset_1.csv")

# --------------------------------------------------
# Dataset for training
# --------------------------------------------------
X = df[["ecc", "theta_dot", "omega", "theta"]].values

# Labels (0=close, 1=open, 2=chaos)
y = df[["prob_close", "prob_open", "prob_chaos"]].values.argmax(axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, shuffle=True)


# -------------------------------------------------- 
# XGBoost model 
# -------------------------------------------------- 
model = Pipeline([
    ("rbf1", RBFSampler(
        gamma=0.13166915376879654,
        n_components=241
    )),

    ("rbf2", RBFSampler(
        gamma=0.22285520277637744,
        n_components=207
    )),

    ("scaler", RobustScaler()),

    ("xgb",
        XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            learning_rate=0.14397422402032742,
            max_depth=11,
            min_child_weight=3,
            n_estimators=296,
            subsample=0.7902650618229197,
            colsample_bytree=0.7887496423829872,
            n_jobs=1,
            verbosity=0,
            eval_metric="mlogloss"
        )
    )
])

model.fit(X_train, y_train)

# --------------------------------------------------
# Evaluate performance
# --------------------------------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------
cm = confusion_matrix(y_test, y_pred)

class_labels = ["chaos", "circularization", "resonance"]

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.xlabel("Predicted", fontsize=14)
plt.ylabel("True", fontsize=14)
plt.title("Confusion Matrix", fontsize=16)
plt.tight_layout()

# Save in EPS format (vector, publication quality)
plt.savefig("CM_XGboost.eps", format="eps")

plt.close()

# --------------------------------------------------
# Save trained model
# --------------------------------------------------
joblib.dump(model, "xgboost_model.pkl")

# --------------------------------------------------
# Probability maps
# --------------------------------------------------
'''omega_sel = 0.8
theta_sel = 0.0

ecc_vals = np.linspace(0.0, 0.2, 1000)
thetadot_vals = np.linspace(-1.0, 4.0, 1000)

E, T = np.meshgrid(ecc_vals, thetadot_vals)

grid = np.c_[
    E.ravel(),
    T.ravel(),
    np.full(E.size, omega_sel),
    np.full(E.size, theta_sel)
]

# Predict probabilities
probs = model.predict_proba(grid)

# --------------------------------------------------
# REGIME MAP (close / open / chaos)
# --------------------------------------------------
pred_class = np.argmax(probs, axis=1).reshape(E.shape)

cmap_regimes = ListedColormap(["blue", "red", "green"])
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_regimes.N)

plt.figure(figsize=(6, 5))

img = plt.pcolormesh(
    T, E, pred_class,
    cmap=cmap_regimes,
    norm=norm,
    shading="auto"
)

cbar = plt.colorbar(img, ticks=[0, 1, 2])
cbar.ax.set_yticklabels(["close", "open", "chaos"])

plt.xlabel(r"$\dot{\theta}$", fontsize=16)
plt.ylabel("e", fontsize=16)

plt.tight_layout()
plt.savefig("diagram_map.png")
plt.close()

# --------------------------------------------------
# UNCERTAINTY MAP (Predictive Entropy)
# --------------------------------------------------
eps = 1e-12
entropy = -np.sum(probs * np.log(probs + eps), axis=1)
entropy_map = entropy.reshape(E.shape)

plt.figure(figsize=(6, 5))

img = plt.pcolormesh(
    T, E, entropy_map,
    shading="auto",
    cmap="inferno"
)

cbar = plt.colorbar(img)
cbar.set_label("Predictive Entropy", fontsize=14)

plt.xlabel(r"$\dot{\theta}$", fontsize=16)
plt.ylabel("e", fontsize=16)
plt.title("Uncertainty Map", fontsize=16)

plt.tight_layout()
plt.savefig("diagram_uncertainty.png")
plt.close()'''

