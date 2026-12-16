import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "svm.pkl", "rb") as f:
    model = pickle.load(f)

# Category codes assume LabelEncoder (alphabetical order).
# Check these against your training notebook.
YES_NO = [("No", 0), ("Yes", 1)]
SELECTS = {
    "Gender": ("Gender", [("Female", 0), ("Male", 1)]),
    "Married": ("Married", YES_NO),
    "Dependents": ("Dependents", [("0", 0), ("1", 1), ("2", 2), ("3 or more", 3)]),
    "Education": ("Education", [("Graduate", 0), ("Not graduate", 1)]),
    "Self_Employed": ("Self-employed", YES_NO),
    "Credit_History": ("Credit history meets guidelines", [("Yes", 1), ("No", 0)]),
    "Property_Area": ("Property area", [("Rural", 0), ("Semiurban", 1), ("Urban", 2)]),
}
# name: (label, default, minimum)
NUMBERS = {
    "ApplicantIncome": ("Applicant monthly income", 5000, 0),
    "CoapplicantIncome": ("Co-applicant monthly income", 0, 0),
    "LoanAmount": ("Loan amount (in thousands)", 130, 1),
    "Loan_Amount_Term": ("Loan term (months)", 360, 1),
}
GROUPS = [
    ("About you", ["Gender", "Married", "Dependents", "Education", "Self_Employed"]),
    ("Income", ["ApplicantIncome", "CoapplicantIncome", "Credit_History"]),
    ("The loan", ["LoanAmount", "Loan_Amount_Term", "Property_Area"]),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan eligibility check</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&family=Public+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--ink:#10342b;--paper:#e9f2ee;--sheet:#fff;--line:#b9d0c7;--yes:#0b7a4b;--no:#b3261e}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 'Public Sans',system-ui,sans-serif}
header{background:var(--ink);color:#fff;padding:40px 20px 90px}
.wrap{max-width:980px;margin:auto}
h1{font:800 clamp(2rem,6vw,3.4rem)/1.05 'Bricolage Grotesque',sans-serif;margin:0 0 8px}
header p{margin:0;color:#c5ded5}
main{max-width:1020px;margin:-55px auto 40px;padding:0 20px;display:grid;grid-template-columns:1fr 300px;gap:20px;align-items:start}
form,aside{background:var(--sheet);border-radius:14px;padding:28px;box-shadow:0 12px 30px #10342b1f}
fieldset{border:0;padding:0;margin:0 0 26px;display:grid;grid-template-columns:1fr 1fr;gap:16px}
legend{font:800 1.3rem 'Bricolage Grotesque',sans-serif;margin-bottom:12px}
label{display:flex;flex-direction:column;justify-content:flex-end;font-weight:600;font-size:.9rem;gap:5px}
input,select{font:inherit;color:inherit;background:#f6faf8;border:1px solid var(--line);border-radius:8px;padding:11px;width:100%}
input:focus,select:focus,button:focus-visible{outline:3px solid #3fae86;outline-offset:1px}
button{font:800 1.1rem 'Bricolage Grotesque',sans-serif;width:100%;padding:15px;border:0;border-radius:8px;background:var(--ink);color:#fff;cursor:pointer}
aside{position:sticky;top:20px;text-align:center}
.stamp{margin:24px 8px;padding:22px 8px;border:6px double currentColor;border-radius:10px;font:800 1.9rem 'Bricolage Grotesque',sans-serif;transform:rotate(-6deg)}
.yes{color:var(--yes)}.no{color:var(--no)}.wait{color:var(--line)}
@media(max-width:760px){main{grid-template-columns:1fr}aside{position:static;order:-1}}
@media(max-width:480px){fieldset{grid-template-columns:1fr}form{padding:20px}}
</style>
</head>
<body>
<header><div class="wrap"><h1>Loan eligibility check</h1><p>Fill in the application to see what the model predicts.</p></div></header>
<main>
<form method="post" action="/#result">
  {% for title, fields in groups %}
  <fieldset><legend>{{ title }}</legend>
    {% for name in fields %}
      {% if name in selects %}
      <label>{{ selects[name][0] }}
        <select name="{{ name }}">
          {% for text, code in selects[name][1] %}
          <option value="{{ code }}" {% if values.get(name) == code|string %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      </label>
      {% else %}
      <label>{{ numbers[name][0] }}
        <input type="number" step="any" required name="{{ name }}" min="{{ numbers[name][2] }}" value="{{ values.get(name, numbers[name][1]) }}">
      </label>
      {% endif %}
    {% endfor %}
  </fieldset>
  {% endfor %}
  <button type="submit">Check eligibility</button>
</form>
<aside id="result" aria-live="polite">
  <strong>Model result</strong>
  {% if error %}<p class="no">{{ error }}</p>
  {% elif result == "Y" %}<div class="stamp yes">Approved</div>
  {% elif result == "N" %}<div class="stamp no">Not approved</div>
  {% else %}<div class="stamp wait">Pending</div>{% endif %}
  <p>This is a model prediction, not a lending decision.</p>
</aside>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            row = {name: float(request.form[name]) for name in model.feature_names_in_}
            frame = pd.DataFrame([row], columns=model.feature_names_in_)
            result = model.predict(frame)[0]
        except (KeyError, ValueError):
            error = "Fill in every field with a valid number, then try again."
    return render_template_string(
        PAGE, groups=GROUPS, selects=SELECTS, numbers=NUMBERS,
        values=request.form, result=result, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
