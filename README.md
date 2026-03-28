# weather_prediction_machine_project
# 🌦️ Weather Prediction Model using Machine Learning

A simple yet effective Python-based Machine Learning project that predicts atmospheric temperature using **Linear Regression**. This model analyzes the relationship between humidity, air pressure, and wind speed to estimate the temperature.

## 🚀 Project Overview
This project demonstrates the core workflow of a Data Science project:
* **Data Generation:** Creating synthetic weather data for training.
* **Data Visualization:** Using Matplotlib to find correlations between weather factors.
* **Model Training:** Implementing a Linear Regression model using `Scikit-Learn`.
* **Evaluation:** Measuring accuracy using Mean Absolute Error (MAE) and Mean Squared Error (MSE).

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Libraries:** * `pandas` (Data Manipulation)
    * `numpy` (Numerical Calculations)
    * `matplotlib` (Data Visualization)
    * `scikit-learn` (Machine Learning)

## 📊 How It Works
The model uses the following features to predict temperature:
1. **Humidity (%)**
2. **Pressure (hPa)**
3. **Wind Speed (km/h)**

It follows the linear equation:
$$Temperature = \beta_0 + \beta_1(Humidity) + \beta_2(Pressure) + \beta_3(WindSpeed)$$

## ⚙️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/weather-prediction-ml.git](https://github.com/YOUR_USERNAME/weather-prediction-ml.git)
   cd weather-prediction-ml
