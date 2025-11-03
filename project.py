import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, classification_report, accuracy_score
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Load USGS earthquake data
file_path = 'C:/Users/HP OMEN/OneDrive/Desktop/earthquick/all_month.csv'

print("=" * 70)
print("EARTHQUAKE FORECASTING SYSTEM - PREDICTING FUTURE SEISMIC ACTIVITY")
print("=" * 70)
print(f"\nLoading data from: {file_path}")

df = pd.read_csv(file_path)
print(f"Loaded {len(df)} earthquake records")

# Convert time to datetime
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time')

# Select relevant features
required_cols = ['time', 'latitude', 'longitude', 'depth', 'mag']
df = df[required_cols].copy()
df = df.dropna()
df.rename(columns={'mag': 'magnitude'}, inplace=True)

print(f"Clean dataset: {len(df)} records")
print(f"Date range: {df['time'].min()} to {df['time'].max()}")

# ============================================================================
# PART 1: REGIONAL EARTHQUAKE PROBABILITY PREDICTION
# ============================================================================

print("\n" + "=" * 70)
print("PART 1: PREDICTING EARTHQUAKE PROBABILITY BY REGION")
print("=" * 70)

# Create spatial grid (divide world into regions)
lat_bins = 36  # 5-degree bins
lon_bins = 72  # 5-degree bins

df['lat_bin'] = pd.cut(df['latitude'], bins=lat_bins, labels=False)
df['lon_bin'] = pd.cut(df['longitude'], bins=lon_bins, labels=False)
df['region_id'] = df['lat_bin'] * lon_bins + df['lon_bin']

# Calculate historical earthquake features per region
region_features = df.groupby('region_id').agg({
    'magnitude': ['count', 'mean', 'max', 'std'],
    'depth': ['mean', 'std'],
    'latitude': 'mean',
    'longitude': 'mean'
}).reset_index()

region_features.columns = ['region_id', 'eq_count', 'avg_mag', 'max_mag', 
                           'std_mag', 'avg_depth', 'std_depth', 'lat', 'lon']

# Fill NaN values
region_features = region_features.fillna(0)

# Create target: will this region have a magnitude 4.5+ earthquake?
significant_regions = df[df['magnitude'] >= 4.5]['region_id'].unique()
region_features['has_significant'] = region_features['region_id'].isin(significant_regions).astype(int)

print(f"\nTotal regions analyzed: {len(region_features)}")
print(f"Regions with magnitude 4.5+ earthquakes: {region_features['has_significant'].sum()}")

# Prepare ML model for regional risk
X_region = region_features[['eq_count', 'avg_mag', 'max_mag', 'std_mag', 
                            'avg_depth', 'std_depth', 'lat', 'lon']]
y_region = region_features['has_significant']

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_region, y_region, test_size=0.2, random_state=42, stratify=y_region
)

scaler_region = StandardScaler()
X_train_r_scaled = scaler_region.fit_transform(X_train_r)
X_test_r_scaled = scaler_region.transform(X_test_r)

# Train model
print("\nTraining Regional Risk Model...")
risk_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
risk_model.fit(X_train_r_scaled, y_train_r)

y_pred_r = risk_model.predict(X_test_r_scaled)
y_pred_proba_r = risk_model.predict_proba(X_test_r_scaled)[:, 1]

accuracy_r = accuracy_score(y_test_r, y_pred_r)
print(f"Regional Risk Model Accuracy: {accuracy_r*100:.2f}%")

# ============================================================================
# PART 2: TIME-SERIES MAGNITUDE FORECASTING
# ============================================================================

print("\n" + "=" * 70)
print("PART 2: FORECASTING EARTHQUAKE MAGNITUDES (TIME-SERIES)")
print("=" * 70)

# Create time-based features
df['hour'] = df['time'].dt.hour
df['day'] = df['time'].dt.day
df['month'] = df['time'].dt.month
df['day_of_week'] = df['time'].dt.dayofweek
df['day_of_year'] = df['time'].dt.dayofyear

# Sort by time and create sequence features
df = df.sort_values('time').reset_index(drop=True)

# Create lag features (historical patterns)
window_size = 10
for i in range(1, window_size + 1):
    df[f'mag_lag_{i}'] = df['magnitude'].shift(i)
    df[f'depth_lag_{i}'] = df['depth'].shift(i)

# Rolling statistics (recent activity)
df['mag_rolling_mean'] = df['magnitude'].rolling(window=window_size).mean()
df['mag_rolling_std'] = df['magnitude'].rolling(window=window_size).std()
df['mag_rolling_max'] = df['magnitude'].rolling(window=window_size).max()

# Count recent earthquakes in same region
df['recent_eq_count'] = df.groupby('region_id')['magnitude'].rolling(window=20).count().reset_index(0, drop=True)

# Drop rows with NaN (from lag/rolling features)
df_ml = df.dropna().copy()

print(f"\nTime-series dataset: {len(df_ml)} records")

# Select features for magnitude prediction
feature_cols = ['latitude', 'longitude', 'depth', 'hour', 'month', 'day_of_week']
feature_cols += [f'mag_lag_{i}' for i in range(1, window_size + 1)]
feature_cols += [f'depth_lag_{i}' for i in range(1, window_size + 1)]
feature_cols += ['mag_rolling_mean', 'mag_rolling_std', 'mag_rolling_max', 'recent_eq_count']

X_ts = df_ml[feature_cols]
y_ts = df_ml['magnitude']

# Split chronologically (important for time-series!)
split_idx = int(len(X_ts) * 0.8)
X_train_ts = X_ts[:split_idx]
X_test_ts = X_ts[split_idx:]
y_train_ts = y_ts[:split_idx]
y_test_ts = y_ts[split_idx:]

scaler_ts = StandardScaler()
X_train_ts_scaled = scaler_ts.fit_transform(X_train_ts)
X_test_ts_scaled = scaler_ts.transform(X_test_ts)

# Train forecasting model
print("\nTraining Time-Series Forecasting Model...")
forecast_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
forecast_model.fit(X_train_ts_scaled, y_train_ts)

y_pred_ts = forecast_model.predict(X_test_ts_scaled)

# Evaluate
mse = mean_squared_error(y_test_ts, y_pred_ts)
mae = mean_absolute_error(y_test_ts, y_pred_ts)
rmse = np.sqrt(mse)

print(f"\nMagnitude Forecasting Performance:")
print(f"  RMSE: {rmse:.3f}")
print(f"  MAE: {mae:.3f}")

# ============================================================================
# VISUALIZATIONS
# ============================================================================

fig = plt.figure(figsize=(16, 12))

# Plot 1: Regional Risk Map
ax1 = plt.subplot(2, 3, 1)
scatter = ax1.scatter(region_features['lon'], region_features['lat'], 
                     c=y_pred_proba_r if len(y_pred_proba_r) == len(region_features) else region_features['has_significant'],
                     s=region_features['eq_count']*2, 
                     cmap='YlOrRd', alpha=0.6, edgecolors='black', linewidth=0.5)
ax1.set_xlabel('Longitude')
ax1.set_ylabel('Latitude')
ax1.set_title('Regional Earthquake Risk Probability')
plt.colorbar(scatter, ax=ax1, label='Risk Probability')

# Plot 2: Actual vs Predicted Magnitudes
ax2 = plt.subplot(2, 3, 2)
ax2.scatter(y_test_ts, y_pred_ts, alpha=0.5, s=20)
ax2.plot([y_test_ts.min(), y_test_ts.max()], 
         [y_test_ts.min(), y_test_ts.max()], 'r--', lw=2)
ax2.set_xlabel('Actual Magnitude')
ax2.set_ylabel('Predicted Magnitude')
ax2.set_title(f'Magnitude Forecast (RMSE: {rmse:.3f})')
ax2.grid(True, alpha=0.3)

# Plot 3: Time-series of predictions
ax3 = plt.subplot(2, 3, 3)
test_times = df_ml.iloc[split_idx:]['time'].values
sample_size = min(200, len(test_times))
ax3.plot(range(sample_size), y_test_ts.values[:sample_size], 
         label='Actual', alpha=0.7, linewidth=2)
ax3.plot(range(sample_size), y_pred_ts[:sample_size], 
         label='Predicted', alpha=0.7, linewidth=2)
ax3.set_xlabel('Time Step')
ax3.set_ylabel('Magnitude')
ax3.set_title('Magnitude Forecast Over Time')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 4: Feature Importance (Forecasting)
ax4 = plt.subplot(2, 3, 4)
feature_imp = pd.DataFrame({
    'feature': feature_cols,
    'importance': forecast_model.feature_importances_
}).sort_values('importance', ascending=False).head(10)
ax4.barh(feature_imp['feature'], feature_imp['importance'], color='steelblue')
ax4.set_xlabel('Importance')
ax4.set_title('Top 10 Important Features for Magnitude Forecasting')
ax4.invert_yaxis()

# Plot 5: Error Distribution
ax5 = plt.subplot(2, 3, 5)
errors = y_test_ts.values - y_pred_ts
ax5.hist(errors, bins=50, color='coral', edgecolor='black', alpha=0.7)
ax5.axvline(0, color='red', linestyle='--', linewidth=2)
ax5.set_xlabel('Prediction Error')
ax5.set_ylabel('Frequency')
ax5.set_title('Forecast Error Distribution')
ax5.grid(True, alpha=0.3)

# Plot 6: Magnitude distribution
ax6 = plt.subplot(2, 3, 6)
ax6.hist(df['magnitude'], bins=50, color='teal', edgecolor='black', alpha=0.7)
ax6.set_xlabel('Magnitude')
ax6.set_ylabel('Frequency')
ax6.set_title('Earthquake Magnitude Distribution')
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('earthquake_forecasting_results.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualizations saved as 'earthquake_forecasting_results.png'")

# ============================================================================
# FUTURE PREDICTIONS
# ============================================================================

print("\n" + "=" * 70)
print("SAMPLE FORECASTS FOR HIGH-RISK REGIONS")
print("=" * 70)

# Get top 5 highest risk regions
high_risk = region_features.nlargest(5, 'eq_count')

for idx, row in high_risk.iterrows():
    risk_prob = risk_model.predict_proba(
        scaler_region.transform([[row['eq_count'], row['avg_mag'], row['max_mag'], 
                                 row['std_mag'], row['avg_depth'], row['std_depth'],
                                 row['lat'], row['lon']]])
    )[0][1]
    
    print(f"\nRegion: Lat {row['lat']:.2f}, Lon {row['lon']:.2f}")
    print(f"  Historical earthquakes: {int(row['eq_count'])}")
    print(f"  Average magnitude: {row['avg_mag']:.2f}")
    print(f"  Risk of magnitude 4.5+ earthquake: {risk_prob*100:.1f}%")

print("\n" + "=" * 70)
print("PROJECT COMPLETE!")
print("=" * 70)
print("\nWhat this forecasting system predicts:")
print("1. Geographic risk: Which regions are likely to have significant earthquakes")
print("2. Magnitude forecasting: Expected magnitude of next earthquakes based on patterns")
print("3. Time-series patterns: Using historical sequence to predict future events")
print("\nLimitations:")
print("- Earthquake prediction is extremely difficult (even for scientists)")
print("- This model uses statistical patterns, not geological/tectonic data")
print("- Predictions are probabilistic, not deterministic")
print("- Real forecasting needs years of data and seismological expertise")