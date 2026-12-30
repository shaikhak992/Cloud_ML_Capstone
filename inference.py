
import joblib
import pandas as pd
import math

# Load saved model and information
model = joblib.load("models/xgboost_model.pkl")
model_info = joblib.load("models/model_info.pkl")

FEATURE_ORDER = model_info["feature_order"]
FEATURES = model_info["features"]

def predict_machine_failure(machine_data):

    # Check missing fields
    if not isinstance(machine_data, dict):
        raise ValueError("Input must be a dictionary")

    if set(machine_data.keys()) != set(FEATURES):
        raise ValueError("Missing or unexpected input fields")

    # Check machine Type
    if machine_data["Type"] not in ["L", "M", "H"]:
        raise ValueError("Type must be L, M, or H")

    # Check numeric values
    for feature in FEATURES:
        if feature != "Type":
            try:
                value = float(machine_data[feature])
            except (ValueError, TypeError):
                raise ValueError(f"{feature} must be numeric")

            if not math.isfinite(value):
                raise ValueError(f"{feature} must be finite")

            machine_data[feature] = value

    # Prepare input
    data = pd.DataFrame([machine_data])
    data = pd.get_dummies(data, columns=["Type"], dtype=int)
    data = data.reindex(columns=FEATURE_ORDER, fill_value=0)

    # Predict
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    return {
        "prediction": int(prediction),
        "result": "Machine Failure" if prediction == 1 else "No Machine Failure",
        "failure_probability": round(float(probability), 4)
    }


if __name__ == "__main__":
    sample = {
        "Type": "L",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100
    }
    # Test invalid inputs
    invalid_tests = [
        {
            "Type": "L",
            "Air temperature [K]": 300,
            "Process temperature [K]": 310,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 40
        },
        {
            "Type": "X",
            "Air temperature [K]": 300,
            "Process temperature [K]": 310,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 40,
            "Tool wear [min]": 100
        },
        {
            "Type": "L",
            "Air temperature [K]": "abc",
            "Process temperature [K]": 310,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 40,
            "Tool wear [min]": 100
        },
        {
            "Type": "L",
            "Air temperature [K]": float("inf"),
            "Process temperature [K]": 310,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 40,
            "Tool wear [min]": 100
        }
    ]

    for i, test in enumerate(invalid_tests, 1):
        try:
            predict_machine_failure(test)
        except ValueError as error:
            print(f"Invalid test {i}: Rejected - {error}")
    # Test six valid inputs
    valid_tests = [
        {"Type": "L", "Air temperature [K]": 300, "Process temperature [K]": 310, "Rotational speed [rpm]": 1500, "Torque [Nm]": 40, "Tool wear [min]": 100},
        {"Type": "M", "Air temperature [K]": 298, "Process temperature [K]": 308, "Rotational speed [rpm]": 1400, "Torque [Nm]": 45, "Tool wear [min]": 120},
        {"Type": "H", "Air temperature [K]": 302, "Process temperature [K]": 312, "Rotational speed [rpm]": 1600, "Torque [Nm]": 35, "Tool wear [min]": 80},
        {"Type": "L", "Air temperature [K]": 304, "Process temperature [K]": 313, "Rotational speed [rpm]": 1200, "Torque [Nm]": 60, "Tool wear [min]": 200},
        {"Type": "M", "Air temperature [K]": 299, "Process temperature [K]": 309, "Rotational speed [rpm]": 1800, "Torque [Nm]": 30, "Tool wear [min]": 50},
        {"Type": "H", "Air temperature [K]": 301, "Process temperature [K]": 311, "Rotational speed [rpm]": 1300, "Torque [Nm]": 55, "Tool wear [min]": 230}
    ]

    print("\nSix valid prediction tests:")
    for i, test in enumerate(valid_tests, 1):
        print(f"Test {i}:", predict_machine_failure(test))
    print(predict_machine_failure(sample))

    import csv
    import os

    os.makedirs("outputs", exist_ok=True)

    with open("outputs/valid_predictions.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Test",
            "Prediction",
            "Result",
            "Failure Probability"
        ])

        for i, test in enumerate(valid_tests, 1):
            result = predict_machine_failure(test)

            writer.writerow([
                i,
                result["prediction"],
                result["result"],
                result["failure_probability"]
            ])

    print("Six predictions saved to outputs/valid_predictions.csv")