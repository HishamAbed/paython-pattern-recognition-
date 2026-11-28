
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Create Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Exam_Score': [45, 50, 55, 65, 70, 75, 85, 90, 95, 100]
}

df = pd.DataFrame(data)

print(df)

# Step 2: Data Cleaning
print(df.isna().sum())
df = df.ffill()

# Step 3: Feature Selection
x = np.array(df['Study_Hours']).reshape(-1, 1)
y = np.array(df['Exam_Score']).reshape(-1, 1)

# Step 4: Create Model
model = LinearRegression()
model.fit(x, y)

# Step 5: Get Results
print("Intercept:", model.intercept_)
print("Slope:", model.coef_)

# Step 6: Prediction
y_pred = model.predict(x)

print("Predicted Scores:")
print(y_pred)

# Predict for 6 study hours
new_prediction = model.predict([[6]])
print("Prediction for 6 hours:", new_prediction[0][0])

# Step 7: Visualization
plt.scatter(x, y)
plt.plot(x, y_pred, color='k')

plt.xlabel('Study Hours')
plt.ylabel('Exam Score')
plt.title('Study Hours vs Exam Score')

plt.show()
