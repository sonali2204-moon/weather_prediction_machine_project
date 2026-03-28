import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Generate synthetic weather data
np.random.seed(0)
n_samples = 1000
humidity = np.random.uniform(0, 100, n_samples)
pressure = np.random.uniform(980, 1050, n_samples)
wind_speed = np.random.uniform(0, 30, n_samples)
temperature = 20 + 0.5 * humidity - 0.02 * pressure + 0.1 * wind_speed + np.random.normal(0, 2, n_samples)

# Create a DataFrame from the generated data
weather_data = pd.DataFrame({
    'humidity': humidity,
    'pressure': pressure,
    'wind_speed': wind_speed,
    'temprature': temperature
})

# Visualize the data
plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.scatter(weather_data['humidity'], weather_data['temprature'], alpha=0.5)
plt.xlabel('Humidity')
plt.ylabel('Temprature')
plt.title('Humidity Vs. Temprature')

plt.subplot(2, 2, 2)
plt.scatter(weather_data['pressure'], weather_data['temprature'], alpha=0.5)
plt.xlabel('Pressure')
plt.ylabel('Temprature')
plt.title('Pressure Vs. Temprature')

plt.subplot(2, 2, 3)
plt.scatter(weather_data['wind_speed'], weather_data['temprature'], alpha=0.5)
plt.xlabel('Wind Speed')
plt.ylabel('Temprature')
plt.title('Wind speed Vs. Temprature')

# Split data into features (X) and target (y)
x = weather_data[['humidity', 'pressure', 'wind_speed']]
y = weather_data['temprature']

# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Create and train a Linear regression model
model = LinearRegression()
model.fit(x_train, y_train)

# Make prediction on the test data
y_pred = model.predict(x_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f'Mean Absolute Error: {mae}')
print(f'Mean Squared Error: {mse}')

# Visualizing the model prediction vs. actual values
plt.subplot(2, 2, 4)
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel('Actual Temprature')
plt.ylabel('Predicted Temprature')
plt.title('Actual vs. Predicted Temprature')

# Show the plots
plt.tight_layout()
plt.show()

# Now you can use the trained model to make predictions on new data
new_data = pd.DataFrame({'humidity':[65],'pressure':[1005],'wind_speed':[15]})
prediction = model.predict(new_data)
print(f'Predicted Temprature: {prediction[0]}')

