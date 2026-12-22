import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE = Path(__file__).parent
MODEL_PATH = BASE / "knn.pkl"
if not MODEL_PATH.exists():
    MODEL_PATH = BASE / "knn.pk1"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# name: (label, [(value sent to model, text shown)])
# Category codes assume alphabetical label encoding. Check against your notebook.
SELECTS = {
    "Education": ("Education", [(0, "Bachelors"), (1, "Masters"), (2, "PhD")]),
    "City": ("City", [(0, "Bangalore"), (1, "New Delhi"), (2, "Pune")]),
    "PaymentTier": ("Payment tier", [(1, "Tier 1"), (2, "Tier 2"), (3, "Tier 3")]),
    "Gender": ("Gender", [(0, "Female"), (1, "Male")]),
    "EverBenched": ("Ever benched", [(0, "No"), (1, "Yes")]),
}
# name: (label, min, max, default), taken from the training data ranges
NUMBERS = {
    "JoiningYear": ("Joining year", 2012, 2018, 2016),
    "Age": ("Age", 22, 41, 28),
    "ExperienceInCurrentDomain": ("Years of experience in this domain", 0, 7, 3),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Employee retention predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--ink:#132a3a;--teal:#0f766e;--mint:#e6f4f1;--coral:#c2413a;--line:#cbdcd9}
*{box-sizing:border-box}
body{margin:0;font-family:Sora,system-ui,sans-serif;background:var(--mint);color:var(--ink)}
main{max-width:960px;margin:40px auto;padding:0 16px;display:grid;grid-template-columns:1fr 1.6fr}
header{background:var(--ink);color:#fff;padding:36px 28px;border-radius:20px 0 0 20px}
h1{font-size:2rem;line-height:1.2;margin:0 0 16px}
header p{line-height:1.7;color:#bcd6d3}
.result{margin-top:28px;padding:20px;border-radius:14px;background:var(--teal)}
.result.leave{background:var(--coral)}
.result strong{display:block;font-size:1.25rem;margin-bottom:6px}
form{background:#fff;padding:32px;border-radius:0 20px 20px 0;display:grid;grid-template-columns:1fr 1fr;gap:18px;align-content:start}
label{font-size:.85rem;font-weight:600;display:flex;flex-direction:column;justify-content:flex-end;gap:6px}
input,select{font:inherit;padding:11px;border:1.5px solid var(--line);border-radius:8px;background:#fff;color:var(--ink);width:100%}
:focus-visible{outline:3px solid #f2b134;outline-offset:2px}
button{grid-column:1/-1;font:inherit;font-weight:700;padding:14px;border:0;border-radius:10px;background:var(--teal);color:#fff;cursor:pointer}
button:hover{background:#0b5c56}
.error{grid-column:1/-1;color:var(--coral);margin:0}
@media(max-width:700px){main{grid-template-columns:1fr;margin:16px auto}header{border-radius:20px 20px 0 0}form{grid-template-columns:1fr;border-radius:0 0 20px 20px;padding:24px}}
</style>
</head>
<body>
<main>
<header>
  <h1>Will this employee stay?</h1>
  <p>Enter the employee's details to get a prediction from a K-nearest neighbours model.</p>
  {% if result is not none %}
  <div class="result {{ 'leave' if result == 1 }}" role="status">
    <strong>{{ 'Likely to leave' if result == 1 else 'Likely to stay' }}</strong>
    {{ share }}% of the {{ k }} most similar employees left.
  </div>
  {% endif %}
</header>
<form method="post">
  {% if error %}<p class="error" role="alert">{{ error }}</p>{% endif %}
  {% for name, (label, options) in selects.items() %}
  <label>{{ label }}
    <select name="{{ name }}">
      {% for value, text in options %}
      <option value="{{ value }}" {{ 'selected' if form.get(name) == value|string }}>{{ text }}</option>
      {% endfor %}
    </select>
  </label>
  {% endfor %}
  {% for name, (label, low, high, default) in numbers.items() %}
  <label>{{ label }}
    <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}" value="{{ form.get(name, default) }}" required>
  </label>
  {% endfor %}
  <button type="submit">Predict</button>
</form>
</main>
</body>
</html>"""


def read_inputs(form):
    values = {}
    for name, (label, options) in SELECTS.items():
        value = int(form[name])
        if value not in [v for v, _ in options]:
            raise ValueError(f"Choose a valid option for {label}.")
        values[name] = value
    for name, (label, low, high, _) in NUMBERS.items():
        value = int(form[name])
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        values[name] = value
    # Column order must match the order used in training
    return pd.DataFrame([values])[list(model.feature_names_in_)]


@app.route("/", methods=["GET", "POST"])
def home():
    result = share = error = None
    if request.method == "POST":
        try:
            data = read_inputs(request.form)
            result = int(model.predict(data)[0])
            share = round(float(model.predict_proba(data)[0][1]) * 100)
        except (KeyError, ValueError) as e:
            error = f"Check your entries. {e}"
    return render_template_string(
        PAGE, selects=SELECTS, numbers=NUMBERS, form=request.form,
        result=result, share=share, error=error, k=model.n_neighbors,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))