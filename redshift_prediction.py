import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
file_path = "data/sdss_sample.csv"
with open(file_path, "r") as f:
    lines = f.readlines()

header_row = None
for i, line in enumerate(lines):
    if line.lower().startswith("objid"):
        header_row = i
        break

df = pd.read_csv(file_path, skiprows=header_row)
df.columns = df.columns.str.strip()

# Filter galaxies
galaxy_df = df[df['class'] == 'GALAXY'].copy()

# Features and target
features = ['u', 'g', 'r', 'i', 'z']
X = galaxy_df[features]
y = galaxy_df['redshift']

# Clean data
X = X.apply(pd.to_numeric, errors='coerce')
y = pd.to_numeric(y, errors='coerce')
X.dropna(inplace=True)
y = y[X.index]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train RandomForestRegressor
model = RandomForestRegressor(n_estimators=120, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, y_pred)
from math import sqrt

rmse = sqrt(mean_squared_error(y_test, y_pred))


print("\nRedshift MAE:", mae)
print("Redshift RMSE:", rmse)
