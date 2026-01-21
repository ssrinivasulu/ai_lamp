import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

# Load training data
data = pd.read_csv("lamp_training_data_inverse.csv")

# Prepare input (LDR) and output (LED)
X = data["LDR"].to_numpy().reshape(-1, 1)
y = data["Brightness"].to_numpy().reshape(-1, 1)

# Train linear regression model
model = LinearRegression()
model.fit(X, y)

# Extract weight and bias
w = model.coef_[0][0]
b = model.intercept_[0]

print(f"Weight (w): {w}")
print(f"Bias (b): {b}")

# Function to predict LED brightness from LDR
def predict_led_brightness(ldr_value):
    brightness = w * ldr_value + b
    brightness = np.clip(brightness, 0, 255)  # clamp to PWM range
    return int(brightness)

# Test predictions
test_values = [100, 300, 600, 900]

for ldr in test_values:
    led = predict_led_brightness(ldr)
    print(f"LDR: {ldr} -> LED Brightness: {led}")