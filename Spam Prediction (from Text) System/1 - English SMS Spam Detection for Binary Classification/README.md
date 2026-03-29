# SMS Spam Detection from Text

This submission adapts the provided sentiment-analysis sample into a new NLP project: **SMS spam detection from English text**.

## Problem

- **Input:** SMS text message
- **Output:** `Ham` or `Spam`
- **Dataset source:** UCI Machine Learning Repository, SMS Spam Collection

## Included Files

- `English_SMS_Spam_Detection_BinaryClass.ipynb`: executed notebook for the assignment
- `sms_spam_dataset.csv`: full structured dataset used for the project
- `sample_sms_messages.csv`: 100-row toy dataset
- `cleaned_sample_sms_messages.csv`: cleaned version of the toy dataset
- `naive_bayes_model.pkl`: trained model
- `tfidf_vectorizer.pkl`: saved TF-IDF vectorizer
- `app.py`: Flask deployment app
- `deployment_link.txt`: live URL for the deployed or shared application

## Current Validation

- Toy sample size: 100 messages
- Model: TF-IDF + Multinomial Naive Bayes
- Accuracy on the held-out test split: `0.90`
- Precision on the held-out test split: `0.9105`
- Recall on the held-out test split: `0.90`
- F1-score on the held-out test split: `0.8778`

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_submission.py
.\.venv\Scripts\python.exe app.py
```

Then open `http://127.0.0.1:5000`.

## Deploy on Render

If you deploy this project on Render, use these settings:

- **Root Directory:** `Spam Prediction (from Text) System/1 - English SMS Spam Detection for Binary Classification`
- **Build Command:** `pip install -r requirements.txt && python -c "import nltk; nltk.download('stopwords')"`
- **Start Command:** `gunicorn app:app`

The repository root also includes [render.yaml](C:/Users/ABDUL%20REHMAN/Downloads/Assignment_4_NLP/render.yaml) for Blueprint-based deployment.
