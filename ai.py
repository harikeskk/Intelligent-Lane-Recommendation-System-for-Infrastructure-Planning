import streamlit as st
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

# ---------------- Utility ----------------
def safe_transform(encoder, value):
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    else:
        return -1

# ---------------- Training ----------------
@st.cache_resource
def train_models():
    df = pd.read_csv(r"D:\mini project\road prediction\road_lane_prediction_20000.csv")

    # Drop empty/unnamed columns
    df = df.dropna(axis=1, how="all")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Encode categorical
    categorical_cols = ["road_type"]
    label_encoders = {}
    for col in categorical_cols:
        df[col] = df[col].fillna("None")
        le = LabelEncoder()
        le.fit(df[col])
        df[col] = le.transform(df[col])
        label_encoders[col] = le

    # --- Feature Engineering ---
    df["traffic_density"] = df["vehicles_per_hour"] / (df["current_lane_count"] + 1)
    df["peak_ratio"] = df["peak_hour_traffic"] / (df["vehicles_per_hour"] + 1)

    # Log transform to reduce skew
    df["vehicles_per_hour"] = np.log1p(df["vehicles_per_hour"])
    df["peak_hour_traffic"] = np.log1p(df["peak_hour_traffic"])

    # Features / target
    X = df.drop("recommended_lane_count", axis=1)
    y = df["recommended_lane_count"]

    # Handle missing
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=X.columns)

    # Scale (SVM needs it)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Random Forest (regularized to avoid overfit)
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        max_features="sqrt",
        min_samples_split=10,
        random_state=42
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    # SVM (regularized)
    svm_model = SVC(
        kernel="rbf",
        C=0.5,
        gamma="scale",
        probability=True,
        random_state=42
    )
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)

    # Metrics
    results = {
        "rf_accuracy": accuracy_score(y_test, rf_pred),
        "rf_f1": f1_score(y_test, rf_pred, average="weighted"),
        "rf_report": classification_report(y_test, rf_pred, output_dict=True),
        "rf_conf": confusion_matrix(y_test, rf_pred),
        "svm_accuracy": accuracy_score(y_test, svm_pred),
        "svm_f1": f1_score(y_test, svm_pred, average="weighted"),
        "svm_report": classification_report(y_test, svm_pred, output_dict=True),
        "svm_conf": confusion_matrix(y_test, svm_pred),
    }

    return rf_model, svm_model, label_encoders, X.columns, scaler, imputer, results


# ---------------- Train ----------------
rf_model, svm_model, label_encoders, feature_columns, scaler, imputer, results = train_models()

# ---------------- UI ----------------
st.title("🚦 Road Lane Count Predictor (SVM & RandomForest)")

st.write("Enter the essential road and traffic parameters to predict the **optimal number of lanes**.")

# Inputs
vehicles_per_hour = st.text_input("Vehicles per Hour", "0")
peak_hour_traffic = st.text_input("Peak Hour Traffic", "0")
avg_speed_kmph = st.text_input("Average Speed (km/h)", "40")
vehicle_type_trucks_percent = st.text_input("Trucks (%)", "10")
vehicle_type_buses_percent = st.text_input("Buses (%)", "5")
road_length_km = st.text_input("Road Length (km)", "5")
current_lane_count = st.text_input("Current Lane Count", "2")
road_type = st.selectbox("Road type", ["Highway", "City Road", "Rural"])
speed_limit_kmph = st.text_input("Speed Limit (km/h)", "60")
num_intersections = st.text_input("Number of Intersections", "2")
average_stop_time_sec = st.text_input("Average Stop Time (sec)", "30")
accident_rate_per_month = st.text_input("Accident Rate per Month", "1")

if st.button("Predict Required Lanes 🚧"):
    try:
        if road_type not in label_encoders["road_type"].classes_:
            st.error(f"⚠️ Invalid Road Type. Choose from: {', '.join(label_encoders['road_type'].classes_)}")
        else:
            inputs = {
                "vehicles_per_hour": np.log1p(float(vehicles_per_hour)),
                "peak_hour_traffic": np.log1p(float(peak_hour_traffic)),
                "avg_speed_kmph": float(avg_speed_kmph),
                "vehicle_type_trucks_percent": float(vehicle_type_trucks_percent),
                "vehicle_type_buses_percent": float(vehicle_type_buses_percent),
                "road_length_km": float(road_length_km),
                "current_lane_count": int(current_lane_count),
                "road_type": safe_transform(label_encoders["road_type"], road_type),
                "speed_limit_kmph": float(speed_limit_kmph),
                "num_intersections": int(num_intersections),
                "average_stop_time_sec": float(average_stop_time_sec),
                "accident_rate_per_month": float(accident_rate_per_month),
                "shoulder_width_m": 1.5,
                "queue_length_peak_m": 100.0,
            }

            # Feature engineering for input
            inputs["traffic_density"] = inputs["vehicles_per_hour"] / (inputs["current_lane_count"] + 1)
            inputs["peak_ratio"] = inputs["peak_hour_traffic"] / (inputs["vehicles_per_hour"] + 1)

            input_df = pd.DataFrame([inputs], columns=feature_columns)

            # Impute & scale
            input_df = pd.DataFrame(imputer.transform(input_df), columns=input_df.columns)
            input_scaled = scaler.transform(input_df)

            # Predictions
            rf_prediction = rf_model.predict(input_scaled)[0]
            svm_prediction = svm_model.predict(input_scaled)[0]

            st.success(f"🌲 RandomForest Recommended lane count: {rf_prediction}")
            st.success(f"🔷 SVM Recommended lane count: {svm_prediction}")

            # Model Performance
            st.subheader("📊 Model Performance")
            st.write(f"🌲 RandomForest - Accuracy: {results['rf_accuracy']:.2%}, F1: {results['rf_f1']:.2f}")
            st.write(f"🔷 SVM - Accuracy: {results['svm_accuracy']:.2%}, F1: {results['svm_f1']:.2f}")

            # Confusion Matrix RF
            st.subheader("🌲 RandomForest Confusion Matrix")
            fig, ax = plt.subplots()
            cax = ax.matshow(results["rf_conf"], cmap="Blues")
            fig.colorbar(cax)
            for (i, j), val in np.ndenumerate(results["rf_conf"]):
                ax.text(j, i, f"{val}", ha="center", va="center", color="red")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

            # Confusion Matrix SVM
            st.subheader("🔷 SVM Confusion Matrix")
            fig, ax = plt.subplots()
            cax = ax.matshow(results["svm_conf"], cmap="Greens")
            fig.colorbar(cax)
            for (i, j), val in np.ndenumerate(results["svm_conf"]):
                ax.text(j, i, f"{val}", ha="center", va="center", color="red")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

    except Exception as e:
        st.error(f"⚠️ Error: {e}")
