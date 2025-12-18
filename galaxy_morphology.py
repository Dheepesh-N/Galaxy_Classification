import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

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

# Filter only galaxies
galaxy_df = df[df['class'] == 'GALAXY'].copy()

# Check if morphology column exists
if 'subclass' not in galaxy_df.columns:
    raise ValueError("❌ 'subclass' column (morphology) not found in dataset")

# Features & target
features = ['u', 'g', 'r', 'i', 'z']
X = galaxy_df[features]
y = galaxy_df['subclass']  # e.g., SPIRAL, ELLIPTICAL, IRREGULAR

# Clean data
X = X.apply(pd.to_numeric, errors='coerce')
X.dropna(inplace=True)
y = y[X.index]

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

# Train RandomForest
model = RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Results
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=le.classes_))
