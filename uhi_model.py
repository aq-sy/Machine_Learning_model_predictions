import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set file paths relative to the workspace
BASE_DIR = Path(__file__).resolve().parent
UHI_FILE_PATH = BASE_DIR / "Training_data_uhi_index 2025-02-04.csv"
WEATHER_FILE_PATH = BASE_DIR / "weather_data.csv"
BUILDING_FILE_PATH = BASE_DIR / "building_footprints.csv"

# Load datasets
try:
    uhi_data = pd.read_csv(UHI_FILE_PATH)
    weather_data = pd.read_csv(WEATHER_FILE_PATH)
    building_data = pd.read_csv(BUILDING_FILE_PATH)
    print("Datasets loaded successfully!")
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please check if the file paths are correct.")
    exit()

# Display dataset info
print("\nUHI Dataset Columns:\n", uhi_data.columns)
print("\nWeather Dataset Columns:\n", weather_data.columns)
print("\nBuilding Dataset Columns:\n", building_data.columns)

# Check and drop unnecessary columns if needed 
drop_cols = [col for col in ['latitude', 'longitude'] if col in uhi_data.columns]
uhi_data.drop(columns=drop_cols, inplace=True, errors='ignore')

# Normalize timestamp columns for UHI and weather data
uhi_time_col = None
weather_time_col = None
for col in uhi_data.columns:
    if col.lower() in {'timestamp', 'datetime', 'date / time', 'date'}:
        uhi_time_col = col
        break
for col in weather_data.columns:
    if col.lower() in {'timestamp', 'datetime', 'date / time', 'date'}:
        weather_time_col = col
        break

if uhi_time_col and weather_time_col:
    uhi_data['timestamp'] = pd.to_datetime(uhi_data[uhi_time_col], dayfirst=True, errors='coerce')
    weather_data['timestamp'] = pd.to_datetime(weather_data[weather_time_col], dayfirst=True, errors='coerce')
    uhi_data = uhi_data.merge(weather_data.drop(columns=[weather_time_col], errors='ignore'), on='timestamp', how='left')
else:
    print("Warning: Timestamp-like column not found in both datasets. Skipping weather merge.")

# Merge building data if a common key exists
common_key = list(set(uhi_data.columns) & set(building_data.columns))
if common_key:
    uhi_data = uhi_data.merge(building_data, on=common_key[0], how='left')
else:
    print("Warning: No common key found between UHI and building datasets. Skipping building merge.")

# Handle missing values
uhi_data.ffill(inplace=True)

# Drop datetime/timestamp columns before modeling
drop_time_cols = [col for col in uhi_data.columns if col.lower() in {'timestamp', 'datetime', 'date / time', 'date'}]
uhi_data.drop(columns=drop_time_cols, inplace=True, errors='ignore')

# Define target variable
target_col = 'UHI_Index' if 'UHI_Index' in uhi_data.columns else 'UHI Index'
if target_col not in uhi_data.columns:
    print("Error: Target column 'UHI_Index' not found in dataset.")
    exit()

X = uhi_data.drop(columns=[target_col])
y = uhi_data[target_col]

# Convert categorical columns to numeric (if any)
X = pd.get_dummies(X, drop_first=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Random Forest model
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

# Predictions
y_pred = rf_model.predict(X_test)

# Evaluate Model Performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")

# Feature Importance
feature_importance = pd.Series(rf_model.feature_importances_, index=X.columns)
plt.figure(figsize=(10, 6))
feature_importance.nlargest(10).plot(kind='barh', color='skyblue')
plt.title("Top 10 Important Features for UHI Prediction")
plt.xlabel("Feature Importance Score")
plt.ylabel("Features")
plt.show()

# Save predictions locally in the workspace
output_path = BASE_DIR / "uhi_predictions.csv"
submission_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
submission_df.to_csv(output_path, index=False)
print(f"Predictions saved successfully at: {output_path}")
