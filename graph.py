import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os


# =========================================================
# 1. PROJECT FOLDER
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# =========================================================
# 2. FILE PATHS
# =========================================================

csv_file = os.path.join(
    BASE_DIR,
    "Crop_Production.csv"
)

model_file = os.path.join(
    BASE_DIR,
    "models",
    "crop_model.pkl"
)

encoder_file = os.path.join(
    BASE_DIR,
    "models",
    "label_encoder.pkl"
)


# =========================================================
# 3. CHECK CSV FILE
# =========================================================

if not os.path.exists(csv_file):

    print("\nERROR: Crop_Production.csv not found!")

    exit()


# =========================================================
# 4. CHECK MODEL
# =========================================================

if not os.path.exists(model_file):

    print("\nERROR: Trained model not found!")

    print("\nPlease run:")

    print("python train_model.py")

    exit()


# =========================================================
# 5. CHECK ENCODER
# =========================================================

if not os.path.exists(encoder_file):

    print("\nERROR: Label encoder not found!")

    print("\nPlease run:")

    print("python train_model.py")

    exit()


# =========================================================
# 6. LOAD DATASET
# =========================================================

df = pd.read_csv(csv_file)

print("\nDataset loaded successfully!")


# =========================================================
# 7. LOAD MODEL
# =========================================================

model = joblib.load(model_file)

print("Model loaded successfully!")


# =========================================================
# 8. LOAD ENCODER
# =========================================================

encoder = joblib.load(encoder_file)

print("Encoder loaded successfully!")


# =========================================================
# 9. DISPLAY AVAILABLE CROPS
# =========================================================

print("\n========================================")
print("           AVAILABLE CROPS")
print("========================================")

for crop in encoder.classes_:

    print("-", crop)


# =========================================================
# 10. ASK USER FOR CROP
# =========================================================

crop_name = input(
    "\nEnter crop name: "
).strip()


# =========================================================
# 11. FIND THE CORRECT CROP NAME
# =========================================================

selected_crop = None

for crop in encoder.classes_:

    if crop.lower() == crop_name.lower():

        selected_crop = crop

        break


# =========================================================
# 12. CHECK CROP
# =========================================================

if selected_crop is None:

    print("\nERROR: Crop not found!")

    print("\nPlease enter one of these crops:")

    for crop in encoder.classes_:

        print("-", crop)

    exit()


# =========================================================
# 13. GET DATA FOR SELECTED CROP
# =========================================================

crop_df = df[
    df["Crop"].astype(str).str.lower()
    == selected_crop.lower()
].copy()


# =========================================================
# 14. CHECK CROP DATA
# =========================================================

if crop_df.empty:

    print("\nERROR: No data found for this crop!")

    exit()


# =========================================================
# 15. ENCODE CROP
# =========================================================

crop_df["Crop"] = encoder.transform(
    crop_df["Crop"].astype(str)
)


# =========================================================
# 16. PREPARE INPUT DATA
# =========================================================

X_crop = crop_df[
    [
        "Crop",
        "Year"
    ]
]


# =========================================================
# 17. MAKE PREDICTIONS
# =========================================================

predictions = model.predict(
    X_crop
)


# =========================================================
# 18. ADD PREDICTIONS
# =========================================================

crop_df["Predicted"] = predictions


# =========================================================
# 19. SORT DATA BY YEAR
# =========================================================

crop_df = crop_df.sort_values(
    by="Year"
)


# =========================================================
# 20. DISPLAY ACTUAL VS PREDICTED
# =========================================================

print("\n========================================")

print(
    selected_crop,
    "- ACTUAL VS PREDICTED"
)

print("========================================")


result = crop_df[
    [
        "Year",
        "Production",
        "Predicted"
    ]
].copy()


# Round predicted values

result["Predicted"] = result[
    "Predicted"
].round(2)


print(
    result.to_string(
        index=False
    )
)


# =========================================================
# 21. CREATE GRAPH
# =========================================================

plt.figure(
    figsize=(10, 6)
)


# =========================================================
# 22. ACTUAL PRODUCTION
# =========================================================

plt.plot(
    crop_df["Year"],
    crop_df["Production"],
    marker="o",
    linewidth=2,
    label="Actual"
)


# =========================================================
# 23. PREDICTED PRODUCTION
# =========================================================

plt.plot(
    crop_df["Year"],
    crop_df["Predicted"],
    marker="s",
    linewidth=2,
    label="Predicted"
)


# =========================================================
# 24. GRAPH TITLE
# =========================================================

plt.title(
    f"{selected_crop} Production: Actual vs Predicted",
    fontsize=14
)


# =========================================================
# 25. X AXIS
# =========================================================

plt.xlabel(
    "Year",
    fontsize=12
)


# =========================================================
# 26. Y AXIS
# =========================================================

plt.ylabel(
    "Production",
    fontsize=12
)


# =========================================================
# 27. LEGEND
# =========================================================

plt.legend()


# =========================================================
# 28. GRID
# =========================================================

plt.grid(
    True,
    alpha=0.3
)


# =========================================================
# 29. SHOW ALL YEARS
# =========================================================

plt.xticks(
    crop_df["Year"]
)


# =========================================================
# 30. ADJUST GRAPH
# =========================================================

plt.tight_layout()


# =========================================================
# 31. SAVE GRAPH
# =========================================================

graph_file = os.path.join(
    BASE_DIR,
    f"{selected_crop}_actual_vs_predicted.png"
)

plt.savefig(
    graph_file,
    dpi=300
)


# =========================================================
# 32. DISPLAY GRAPH
# =========================================================

plt.show()


# =========================================================
# 33. SUCCESS MESSAGE
# =========================================================

print("\n========================================")
print("           GRAPH CREATED")
print("========================================")

print("\nGraph saved at:")

print(graph_file)

print("\n========================================")