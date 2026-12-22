import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping


# =========================
# 1. LOAD DATA
# =========================
data = pd.read_csv("ann_data.csv")

print("First 20 rows:")
print(data.head(20))

print("\nColumns:", data.columns)
print("Total data points:", len(data))

# =========================
# 2. INPUT & OUTPUT
# =========================
X = data[['Ra', 'H', 'W']].values
y = data[['Nuavg', 'Egen']].values

# =========================
# 3. SCALING
# =========================
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# =========================
# 4. ANN MODEL
# =========================
model = Sequential([
    Dense(32, activation='relu', input_shape=(3,)),  # Input layer
    Dense(32, activation='relu'),  # Hidden layer
    Dense(2)  # Output layer (Nuavg and Egen)
])

# Compile the model using Adam optimizer
model.compile(optimizer='adam', loss='mse')

# =========================
# 5. TRAIN MODEL WITH EARLY STOPPING
# =========================
early_stop = EarlyStopping(patience=30, restore_best_weights=True)

history = model.fit(
    X_scaled,
    y_scaled,
    validation_split=0.2,
    epochs=1200,  # Number of epochs
    callbacks=[early_stop],
    verbose=1
)

print("\nTraining completed using EarlyStopping.")

# =========================
# 6. PREDICTION
# =========================
y_pred_scaled = model.predict(X_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled)

# =========================
# 7. RESULTS TABLE
# =========================
results = pd.DataFrame({
    'Ra': data['Ra'],
    'H': data['H'],
    'W': data['W'],
    'Actual_Nuavg': y[:, 0],
    'Predicted_Nuavg': y_pred[:, 0],
    'Actual_Egen': y[:, 1],
    'Predicted_Egen': y_pred[:, 1]
})

results.to_csv("ANN_predictions.csv", index=False)

print("\n=== ACTUAL vs PREDICTED ===")
print(results)

# =========================
# 8. R2 SCORE
# =========================
r2_nu = r2_score(y[:, 0], y_pred[:, 0])
r2_egen = r2_score(y[:, 1], y_pred[:, 1])

print(f"\nR2 Score (Nuavg): {r2_nu:.4f}")
print(f"R2 Score (Egen): {r2_egen:.4f}")

# =========================
# 9. FEATURE IMPORTANCE (APPROX.)
# =========================
weights = model.layers[0].get_weights()[0]
importance = np.sum(np.abs(weights), axis=1)

importance_df = pd.DataFrame({
    'Parameter': ['Ra', 'H', 'W'],
    'Importance': importance
}).sort_values(by='Importance', ascending=False)

print("\n=== FEATURE IMPORTANCE ===")
print(importance_df)

# =========================
# 10. PLOTS
# =========================

# --- Nuavg --- Plot
plt.figure()
plt.scatter(y[:, 0], y_pred[:, 0])
plt.plot([y[:, 0].min(), y[:, 0].max()],
         [y[:, 0].min(), y[:, 0].max()])
plt.xlabel("Actual", fontsize=14)
plt.ylabel("Predicted", fontsize=14)
plt.title(r"$Nu_{avg}$: Actual vs Predicted", fontsize=13)
plt.savefig("Nuavg_plot.png", dpi=500, bbox_inches='tight')
plt.show()

# --- Egen --- Plot
plt.figure()
plt.scatter(y[:, 1], y_pred[:, 1])
plt.plot([y[:, 1].min(), y[:, 1].max()],
         [y[:, 1].min(), y[:, 1].max()])
plt.xlabel("Actual", fontsize=14)
plt.ylabel("Predicted", fontsize=14)
plt.title(r"$E_{gen}$: Actual vs Predicted", fontsize=13)
plt.savefig("Egen_plot.png", dpi=500, bbox_inches='tight')
plt.show()

# --- Loss Curve --- Plot
plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel("Epoch", fontsize=14)
plt.ylabel("Loss (MSE)", fontsize=14)
plt.title("Training Loss Curve", fontsize=13)
plt.legend()
plt.savefig("loss_curve.png", dpi=500, bbox_inches='tight')
plt.show()

print("\nSaved files:")
print("ANN_predictions.csv")
print("Nuavg_plot.png")
print("Egen_plot.png")
print("loss_curve.png")