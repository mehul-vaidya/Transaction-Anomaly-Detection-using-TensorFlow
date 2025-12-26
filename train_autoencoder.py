# Transaction Anomaly Detection using Autoencoder (TensorFlow)
# Trained ONLY on normal transactions (label = 0)

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load Data
# -----------------------------
data = pd.read_csv("transactions.csv")

X = data.drop("label", axis=1)
y = data["label"]

# -----------------------------
# 2. Preprocessing
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train only on NORMAL transactions
X_train = X_scaled[y == 0]

# Test on full dataset
X_test = X_scaled
y_test = y

# -----------------------------
# 3. Autoencoder Model
# -----------------------------
input_dim = X_train.shape[1]

autoencoder = models.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(input_dim, activation="linear")
])

autoencoder.compile(
    optimizer="adam",
    loss="mse"
)

# -----------------------------
# 4. Training
# -----------------------------
history = autoencoder.fit(
    X_train, X_train,
    epochs=30,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

# -----------------------------
# 5. Reconstruction Error
# -----------------------------
X_test_pred = autoencoder.predict(X_test)
reconstruction_error = np.mean(
    np.square(X_test - X_test_pred),
    axis=1
)

threshold = np.percentile(
    reconstruction_error[y_test == 0],
    95
)

anomaly_preds = (reconstruction_error > threshold).astype(int)

# -----------------------------
# 6. Evaluation
# -----------------------------
print(classification_report(y_test, anomaly_preds))
print("ROC-AUC:", roc_auc_score(y_test, reconstruction_error))

# -----------------------------
# 7. Visualization
# -----------------------------
plt.hist(reconstruction_error[y_test == 0], bins=50, alpha=0.7, label="Normal")
plt.hist(reconstruction_error[y_test == 1], bins=50, alpha=0.7, label="Anomaly")
plt.axvline(threshold, color="red", linestyle="--", label="Threshold")
plt.legend()
plt.title("Reconstruction Error Distribution")
plt.show()

# -----------------------------
# 8. Save Model
# -----------------------------
autoencoder.save("transaction_anomaly_autoencoder.keras")
