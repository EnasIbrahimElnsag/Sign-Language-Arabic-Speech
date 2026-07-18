import numpy as np
import csv
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

csv_file = 'hand_landmarks_data.csv'

X = []
y_raw = []

print("1. Loading and parsing data from CSV...")

try:
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row_idx, row in enumerate(reader):
            if not row:
                continue
            
            if len(row) == 43:
                try:
                    features = [float(val) for val in row[:-1]]
                    label = row[-1].strip()
                    
                    X.append(features)
                    y_raw.append(label)
                except ValueError:
                    print(f"Warning: Skipping row {row_idx} due to conversion error.")
            else:
                pass

except FileNotFoundError:
    print(f"Error: '{csv_file}' not found. Please run capture_landmarks.py first!")
    exit()

if len(X) == 0:
    print("Error: No valid data found in CSV! Please collect data first.")
    exit()

X = np.array(X, dtype=np.float32)

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)

print("\n--- Data Debug Info ---")
print(f"Total valid samples: {X.shape[0]}")
print(f"Features shape (X): {X.shape}")
print(f"Labels shape (y): {y.shape}")
print(f"Data type of X: {X.dtype}")
print(f"Data type of y: {y.dtype}")
print(f"Detected Classes: {list(label_encoder.classes_)}")
print("-----------------------\n")

print("2. Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

print("3. Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

