import pandas as pd
import os
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error


# =========================================================
# 1. FIND PROJECT FOLDER
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

print("\nProject folder:")
print(BASE_DIR)


# =========================================================
# 2. FIND CSV FILE
# =========================================================

csv_file = os.path.join(
    BASE_DIR,
    "Crop_Production.csv"
)


# =========================================================
# 3. CHECK CSV FILE
# =========================================================

if not os.path.exists(csv_file):

    print("\nERROR: Crop_Production.csv was not found!")

    print("\nPlease keep your CSV like this:")

    print(
        "AI agriculture crop production project/"
    )

    print(
        "    Crop_Production.csv"
    )

    print(
        "    train_model.py"
    )

    print(
        "    graph.py"
    )

    exit()


print("\nCSV file found successfully!")
print(csv_file)


# =========================================================
# 4. CHECK WHETHER CSV IS EMPTY
# =========================================================

if os.path.getsize(csv_file) == 0:

    print("\nERROR: Crop_Production.csv is EMPTY!")

    print(
        "\nPlease paste your dataset into the CSV file."
    )

    exit()


# =========================================================
# 5. LOAD DATASET
# =========================================================

try:

    df = pd.read_csv(csv_file)

except pd.errors.EmptyDataError:

    print(
        "\nERROR: CSV file contains no data!"
    )

    exit()


print("\nDataset loaded successfully!")


# =========================================================
# 6. DISPLAY FIRST 5 ROWS
# =========================================================

print("\nFirst 5 rows:")
print(df.head())


# =========================================================
# 7. DISPLAY DATASET INFORMATION
# =========================================================

print("\nDataset information:")

print(
    "Number of rows:",
    len(df)
)

print(
    "Number of columns:",
    len(df.columns)
)


# =========================================================
# 8. CHECK REQUIRED COLUMNS
# =========================================================

required_columns = [
    "Crop",
    "Year",
    "Production"
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    print(
        "\nERROR: Required columns are missing!"
    )

    print(
        "Missing columns:",
        missing_columns
    )

    print(
        "\nYour CSV must contain:"
    )

    print(
        "Crop,Year,Production"
    )

    exit()


print("\nRequired columns found successfully!")


# =========================================================
# 9. REMOVE COMPLETELY EMPTY ROWS
# =========================================================

df = df.dropna(
    how="all"
)


# =========================================================
# 10. CHECK MISSING VALUES
# =========================================================

print("\nMissing values:")

print(
    df[required_columns].isnull().sum()
)


# =========================================================
# 11. REMOVE ROWS WITH MISSING VALUES
# =========================================================

df = df.dropna(
    subset=required_columns
)


# =========================================================
# 12. CONVERT YEAR TO NUMBER
# =========================================================

df["Year"] = pd.to_numeric(
    df["Year"],
    errors="coerce"
)


# =========================================================
# 13. CONVERT PRODUCTION TO NUMBER
# =========================================================

df["Production"] = pd.to_numeric(
    df["Production"],
    errors="coerce"
)


# =========================================================
# 14. REMOVE INVALID NUMERIC ROWS
# =========================================================

df = df.dropna(
    subset=[
        "Year",
        "Production"
    ]
)


# =========================================================
# 15. CHECK DATASET SIZE
# =========================================================

print(
    "\nValid records:",
    len(df)
)


if len(df) < 10:

    print(
        "\nERROR: Not enough data to train the model."
    )

    exit()


# =========================================================
# 16. CREATE LABEL ENCODER
# =========================================================

encoder = LabelEncoder()


# =========================================================
# 17. ENCODE CROP NAMES
# =========================================================

df["Crop"] = encoder.fit_transform(
    df["Crop"].astype(str)
)


# =========================================================
# 18. DISPLAY CROP ENCODING
# =========================================================

print("\nCrop Encoding:")

for number, crop in enumerate(
    encoder.classes_
):

    print(
        crop,
        "=",
        number
    )


# =========================================================
# 19. SELECT INPUT FEATURES
# =========================================================

X = df[
    [
        "Crop",
        "Year"
    ]
]


# =========================================================
# 20. SELECT TARGET
# =========================================================

y = df[
    "Production"
]


# =========================================================
# 21. SPLIT DATASET
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42
)


print("\n========================================")
print("          DATASET SPLIT")
print("========================================")

print(
    "Training records:",
    len(X_train)
)

print(
    "Testing records:",
    len(X_test)
)


# =========================================================
# 22. CREATE RANDOM FOREST MODEL
# =========================================================

model = RandomForestRegressor(

    n_estimators=100,

    random_state=42
)


# =========================================================
# 23. TRAIN MODEL
# =========================================================

print(
    "\nTraining Random Forest model..."
)


model.fit(
    X_train,
    y_train
)


print(
    "Model training completed successfully!"
)


# =========================================================
# 24. MAKE PREDICTIONS
# =========================================================

y_pred = model.predict(
    X_test
)


# =========================================================
# 25. CALCULATE R2 SCORE
# =========================================================

r2 = r2_score(
    y_test,
    y_pred
)


# =========================================================
# 26. CALCULATE RMSE
# =========================================================

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5


# =========================================================
# 27. DISPLAY MODEL PERFORMANCE
# =========================================================

print("\n========================================")
print("          MODEL PERFORMANCE")
print("========================================")

print(
    "R2 Score :",
    round(r2, 4)
)

print(
    "RMSE     :",
    round(rmse, 4)
)

print("========================================")


# =========================================================
# 28. CREATE MODELS FOLDER
# =========================================================

models_folder = os.path.join(
    BASE_DIR,
    "models"
)


os.makedirs(
    models_folder,
    exist_ok=True
)


# =========================================================
# 29. MODEL FILE PATH
# =========================================================

model_file = os.path.join(
    models_folder,
    "crop_model.pkl"
)


# =========================================================
# 30. ENCODER FILE PATH
# =========================================================

encoder_file = os.path.join(
    models_folder,
    "label_encoder.pkl"
)


# =========================================================
# 31. SAVE MODEL
# =========================================================

joblib.dump(
    model,
    model_file
)


# =========================================================
# 32. SAVE ENCODER
# =========================================================

joblib.dump(
    encoder,
    encoder_file
)


# =========================================================
# 33. FINAL MESSAGE
# =========================================================

print("\n========================================")
print("       TRAINING COMPLETED")
print("========================================")

print(
    "\nModel saved at:"
)

print(
    model_file
)

print(
    "\nEncoder saved at:"
)

print(
    encoder_file
)

print("\n========================================")
print("       SUCCESS!")
print("========================================")