import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

df = pd.read_csv("lamp_training_data.csv")
print(df.head())

X = df[["LDR"]]
y = df["Brightness"]

model = LinearRegression().fit(X, y)

x_range = np.linspace(0, 1023, 100)
y_pred = model.predict(x_range.reshape(-1, 1))

plt.scatter(df["LDR"], df["Brightness"], label="Training Data")
plt.plot(x_range, y_pred, color="red", label="Model Prediction")
plt.xlabel("Ambient Light (LDR)")
plt.ylabel("LED Brightness (PWM)")
plt.legend()
plt.grid(True)
plt.show()