from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# ── Manual CORS (no flask-cors dependency needed) ──────────────────
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return response

@app.route("/predict", methods=["OPTIONS"])
def options_predict():
    return jsonify({}), 200

# ── Load Model ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
encoder = joblib.load(os.path.join(BASE_DIR, "encoder.pkl"))

# ── Skill & Recommendation Maps ───────────────────────────────────
CAREER_DATA = {
    "Software Engineer": {
        "skills": ["Data Structures", "Algorithms", "System Design", "Git & Version Control", "REST APIs"],
        "recommendations": [
            "Complete LeetCode Top 100 problems",
            "Take CS50 on edX (free)",
            "Build 2 full-stack projects on GitHub",
            "Learn Docker & basic DevOps",
            "Study System Design (Grokking the System Design Interview)"
        ]
    },
    "Data Scientist": {
        "skills": ["Statistics & Probability", "Python (NumPy, Pandas)", "Machine Learning", "SQL", "Data Visualization"],
        "recommendations": [
            "Complete Andrew Ng's ML Course on Coursera",
            "Practice on Kaggle competitions",
            "Learn Matplotlib & Seaborn",
            "Study Deep Learning basics (fast.ai)",
            "Build a portfolio of 3 ML projects"
        ]
    },
    "Mechanical Engineer": {
        "skills": ["CAD Design (SolidWorks/AutoCAD)", "Thermodynamics", "Fluid Mechanics", "Material Science", "FEA Analysis"],
        "recommendations": [
            "Master SolidWorks or Fusion 360",
            "Take MIT OpenCourseWare Thermodynamics",
            "Do internship in manufacturing sector",
            "Learn MATLAB for simulations",
            "Study GD&T and engineering drawings"
        ]
    },
    "Graphic Designer": {
        "skills": ["Adobe Photoshop", "Adobe Illustrator", "UI/UX Principles", "Typography", "Color Theory"],
        "recommendations": [
            "Build portfolio on Behance or Dribbble",
            "Complete Google UX Design Certificate",
            "Study Dieter Rams' 10 design principles",
            "Learn Figma for UI/UX design",
            "Take Photography basics course"
        ]
    },
    "Teacher": {
        "skills": ["Curriculum Development", "Public Speaking", "Active Listening", "Assessment Design", "Classroom Management"],
        "recommendations": [
            "Get B.Ed or teaching certification",
            "Practice Bloom's Taxonomy in lesson plans",
            "Learn digital tools (Google Classroom, Kahoot)",
            "Take Child Psychology 101 course",
            "Develop a personal teaching philosophy"
        ]
    },
    "Business Analyst": {
        "skills": ["Requirements Gathering", "Data Analysis", "Process Modeling (BPMN)", "SQL & Excel", "Stakeholder Communication"],
        "recommendations": [
            "Get CBAP certification (IIBA)",
            "Learn Power BI or Tableau",
            "Study Agile & Scrum methodology",
            "Practice SQL for business analytics",
            "Take Business Communication course on LinkedIn Learning"
        ]
    }
}

# ── Predict Endpoint ──────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        # Validate required fields
        required = ["age", "math_score"]
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        age = float(data["age"])
        math_score = float(data["math_score"])

        # Use provided optional scores or infer defaults
        logical_score = float(data.get("logical_score", math_score * 0.9))
        communication_score = float(data.get("communication_score", 60))
        creativity_score = float(data.get("creativity_score", 55))

        # Clamp values
        age = max(10, min(25, age))
        math_score = max(0, min(100, math_score))
        logical_score = max(0, min(100, logical_score))
        communication_score = max(0, min(100, communication_score))
        creativity_score = max(0, min(100, creativity_score))

        # Build feature array with proper column names
        import pandas as pd
        features = pd.DataFrame([[age, math_score, logical_score, communication_score, creativity_score]],
                                columns=["age", "math_score", "logical_score", "communication_score", "creativity_score"])

        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        career_name = encoder.inverse_transform([prediction])[0]
        confidence = round(float(np.max(probabilities)) * 100, 1)

        # Get career-specific data
        career_info = CAREER_DATA.get(career_name, {
            "skills": ["Communication", "Problem Solving", "Analytical Thinking"],
            "recommendations": ["Research your field", "Build a portfolio", "Network actively"]
        })

        return jsonify({
            "career": career_name,
            "confidence": confidence,
            "skills": career_info["skills"],
            "recommendations": career_info["recommendations"],
            "all_probabilities": {
                encoder.inverse_transform([i])[0]: round(float(p) * 100, 1)
                for i, p in enumerate(probabilities)
            }
        })

    except ValueError as ve:
        return jsonify({"error": f"Invalid input: {str(ve)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

# ── Health Check ──────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "RandomForest", "version": "1.0"})

# ── Run ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 Zionyx AI Backend running on http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)
