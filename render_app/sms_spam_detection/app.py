from __future__ import annotations

import os

from flask import Flask, render_template, request

from spam_pipeline import MODEL_PATH, VECTORIZER_PATH, load_artifacts, predict_message, prepare_project_files, train_and_evaluate

app = Flask(__name__)


def ensure_model_ready() -> tuple[object, object]:
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        datasets = prepare_project_files(sample_size=100, random_state=42)
        train_and_evaluate(datasets["cleaned_toy_dataset"])

    return load_artifacts()


MODEL, VECTORIZER = ensure_model_ready()


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    prediction = None
    message = ""

    if request.method == "POST":
        message = request.form.get("message", "").strip()
        if message:
            prediction = predict_message(message, MODEL, VECTORIZER)

    return render_template("index.html", message=message, prediction=prediction)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
