import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder
import pickle

# ------------------- LOAD DATA -------------------
df = pd.read_csv("countries of the world.csv")
df.columns = df.columns.str.strip()
df['Region'] = df['Region'].str.strip()
df['Country'] = df['Country'].str.strip()

# ------------------- CLEAN NUMERIC COLUMNS -------------------
for col in df.columns:
    if col not in ['Region', 'Country']:
        df[col] = df[col].astype(str).str.replace(",", ".")
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill missing numeric values with median per region
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    df[col] = df.groupby('Region')[col].transform(lambda x: x.fillna(x.median()))

# For Climate, fill missing with mode per region
if 'Climate' in df.columns:
    df['Climate'] = df.groupby('Region')['Climate'].transform(
        lambda x: x.fillna(x.mode()[0] if not x.mode().empty else np.nan)
    )

# Drop rows with missing target
df = df.dropna(subset=['GDP ($ per capita)'])

# ------------------- FEATURES & TARGET -------------------
feature_columns = [
    'Region', 'Population', 'Area (sq. mi.)', 'Pop. Density (per sq. mi.)',
    'Coastline (coast/area ratio)', 'Net migration', 'Infant mortality (per 1000 births)',
    'Literacy (%)', 'Phones (per 1000)', 'Arable (%)', 'Crops (%)', 'Other (%)',
    'Climate', 'Birthrate', 'Deathrate', 'Agriculture', 'Industry', 'Service'
]

X = df[feature_columns].copy()
y = df['GDP ($ per capita)'].copy()

# ------------------- ENCODE REGION -------------------
le_region = LabelEncoder()
X['Region'] = le_region.fit_transform(X['Region'])

# Save the encoder
pickle.dump(le_region, open("label_encoder_region.pkl", "wb"))

# ------------------- TRAIN-TEST SPLIT -------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------- TRAIN MODEL -------------------
model = DecisionTreeRegressor()
model.fit(X_train, y_train)

# Save the trained model
pickle.dump(model, open("model_dtr.pkl", "wb"))

print("✅ Model and Label Encoder trained successfully!")
