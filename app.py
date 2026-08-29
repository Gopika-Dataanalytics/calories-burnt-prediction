from flask import Flask, request, render_template
import os
import joblib
import pandas as pd
import json
import re
import docx
import PyPDF2

app = Flask(__name__)

# --- CONFIG
UPLOAD_FOLDER = "data"
MODELS_FOLDER = "models"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)

# Keep model keys in the exact order we want displayed
MODEL_FILES = {
    "Linear Regression": "LinearRegression.pkl",
    "Decision Tree": "DecisionTree.pkl",
    "Random Forest": "RandomForest.pkl",
    "XGBoost": "XGBoost.pkl"
}

# Load models (if present)
MODELS = {}
for name, file in MODEL_FILES.items():
    path = os.path.join(MODELS_FOLDER, file)
    if os.path.exists(path):
        try:
            MODELS[name] = joblib.load(path)
        except Exception as e:
            print(f"Failed to load {file}: {e}")
    else:
        print(f"Warning: model file not found: {path}")

# Load performance metrics & best model if available
perf_data = {}
best_model = None
perf_path = os.path.join(MODELS_FOLDER, "model_performance.json")
if os.path.exists(perf_path):
    try:
        with open(perf_path, "r") as f:
            data = json.load(f)
            best_model = data.get("best_model")
            perf_data = data.get("performance", {})
    except Exception as e:
        print("Warning: couldn't read model_performance.json:", e)

# Activity -> valid weathers mapping (expand as you like)
activity_weather_map = {
    "Swimming": ["Indoor", "Sunny", "Cloudy"],
    "Yoga": ["Indoor", "Sunny", "Cloudy"],
    "Weightlifting": ["Indoor"],
    "Hiking": ["Sunny", "Cloudy", "Windy"],
    "Running": ["Sunny", "Cloudy", "Windy"],
    "Cycling": ["Sunny", "Cloudy", "Windy"],
    "Rowing": ["Indoor", "Sunny", "Cloudy"],
    "HIIT": ["Indoor", "Sunny", "Cloudy"],
    "Elliptical": ["Indoor"],
    "Dancing": ["Indoor", "Sunny"],
    "CrossFit": ["Indoor", "Sunny", "Cloudy"],
    "Pilates": ["Indoor", "Sunny", "Cloudy"],
    "Trail_Run": ["Sunny", "Cloudy", "Windy"],
    "Kickboxing": ["Indoor"],
    "Stair_Climb": ["Indoor", "Sunny"]
}

# A small weather multiplier to ensure predictions vary realistically
# You can tune these numbers later
weather_factor = {
    "Sunny": 1.00,
    "Cloudy": 0.95,
    "Windy": 0.90,
    "Indoor": 0.85
}


# ---------------- text extraction / parsing ----------------
def extract_text(file_path):
    text = ""
    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    elif file_path.endswith(".docx"):
        doc = docx.Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])
    elif file_path.endswith(".pdf"):
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            pages = []
            for p in reader.pages:
                txt = p.extract_text()
                if txt:
                    pages.append(txt)
            text = "\n".join(pages)
    return text.strip()


def parse_report(text):
    """
    Extract basic fields from the report text.
    If patterns differ in your files, update regexes accordingly.
    """
    data = {}
    patterns = {
        "Age": r"Age\s*[:\-]?\s*(\d+)",
        "Gender": r"Gender\s*[:\-]?\s*(Male|Female)",
        "Height": r"Height\s*[:\-]?\s*(\d+)",
        "Weight": r"Weight\s*[:\-]?\s*(\d+)",
        "Duration": r"Duration\s*[:\-]?\s*(\d+)",
        "Heart Rate": r"Heart\s*Rate\s*[:\-]?\s*(\d+)",
        "Body Temperature": r"Body\s*Temperature\s*[:\-]?\s*([\d\.]+)",
        "Activity": r"Activity\s*[:\-]?\s*([A-Za-z_ ]+)"
    }

    for k, pat in patterns.items():
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            data[k] = m.group(1).strip()

    # Derived fields if possible
    if "Height" in data and "Weight" in data:
        try:
            h_m = float(data["Height"]) / 100.0
            bmi = float(data["Weight"]) / (h_m ** 2)
            data["BMI"] = round(bmi, 2)
            data["Body_Fat_Percent"] = round((1.20 * bmi) + (0.23 * float(data.get("Age", 30))) - 16.2, 2)
        except Exception:
            pass

    return data


# ---------------- main route ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    extracted_text = None
    parsed_data = {}
    detected_activity = None
    weather_predictions = None
    error = None

    if request.method == "POST":
        file = request.files.get("report")
        if file and file.filename:
            # Save uploaded file
            save_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(save_path)

            # Extract and parse
            extracted_text = extract_text(save_path)
            parsed_data = parse_report(extracted_text)
            detected_activity = parsed_data.get("Activity", "").strip()

            # Determine valid weathers from mapping
            valid_weathers = activity_weather_map.get(detected_activity, ["Indoor", "Sunny", "Cloudy"])

            # Build predictions for each valid weather (all models, fixed order)
            weather_predictions = {}
            try:
                for w in valid_weathers:
                    # prepare one-row dataframe (make sure column names match your training)
                    input_row = {
                        "Age": float(parsed_data.get("Age", 30)),
                        "Height": float(parsed_data.get("Height", 160)),
                        "Weight": float(parsed_data.get("Weight", 60)),
                        "BMI": float(parsed_data.get("BMI", 22)),
                        "Body_Fat_Percent": float(parsed_data.get("Body_Fat_Percent", 20)),
                        "Duration": float(parsed_data.get("Duration", 30)),
                        "Heart Rate": float(parsed_data.get("Heart Rate", 70)),
                        "Body Temperature": float(parsed_data.get("Body Temperature", 36.5)),
                        "Gender": parsed_data.get("Gender", "Male"),
                        "Activity": detected_activity,
                        "Weather_Condition": w
                    }
                    df = pd.DataFrame([input_row])

                    # Predict with each model in fixed order, then apply weather factor
                    preds = {}
                    for model_name in MODEL_FILES.keys():
                        if model_name in MODELS:
                            raw = float(MODELS[model_name].predict(df)[0])
                            factor = weather_factor.get(w, 1.0)
                            preds[model_name] = round(raw * factor, 2)
                    weather_predictions[w] = preds

            except Exception as e:
                error = f"Prediction error: {e}"
        else:
            error = "No file uploaded."

    return render_template(
        "index.html",
        extracted_text=extracted_text,
        parsed_data=parsed_data,
        detected_activity=detected_activity,
        weather_predictions=weather_predictions,
        best_model=best_model,
        perf_data=perf_data,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
