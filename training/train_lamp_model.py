import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

# Load sample dataset you just created
df = pd.read_csv("lamp_training_data_inverse.csv")

X = df[['LDR']]
y = df['Brightness']

model = LinearRegression().fit(X, y)

w = model.coef_[0]
b = model.intercept_

print("Learned model:")
print("  w =", w)
print("  b =", b)