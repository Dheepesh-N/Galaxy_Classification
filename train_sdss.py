import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

file_path = "data/sdss_sample.csv"

with open(file_path, "r") as f:
    lines = f.readlines()

header_row = None
for i, line in enumerate(lines):
    if line.lower().startswith("objid"):
        header_row = i
        break

if header_row is None:
    raise ValueError("❌ Could not find header row starting with 'objid'")

df = pd.read_csv(
    file_path,
    skiprows=header_row
)

df.columns = df.columns.str.strip()

print("Columns detected:\n", df.columns)


features = ['u', 'g', 'r', 'i', 'z']

if not all(col in df.columns for col in features):
    raise ValueError("❌ Photometric columns not found")

X = df[features]

if 'class' not in df.columns:
    raise ValueError("❌ 'class' column not found")

le = LabelEncoder()
y = le.fit_transform(df['class'])  # GALAXY / STAR / QSO

X = X.apply(pd.to_numeric, errors='coerce')
X.dropna(inplace=True)
y = y[X.index]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=120,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=le.classes_))
