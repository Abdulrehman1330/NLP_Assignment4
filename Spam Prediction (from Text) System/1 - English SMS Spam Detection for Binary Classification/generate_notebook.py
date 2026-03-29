from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat as nbf

PROJECT_DIR = Path(__file__).resolve().parent
NOTEBOOK_PATH = PROJECT_DIR / "English_SMS_Spam_Detection_BinaryClass.ipynb"


def _markdown_cell(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip() + "\n")


def _code_cell(code: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(textwrap.dedent(code).strip() + "\n")


def write_notebook(kernel_name: str = "assignment4_nlp_venv") -> Path:
    notebook = nbf.v4.new_notebook()

    notebook.cells = [
        _markdown_cell(
            """
            # <center>SMS Spam Detection from English Text</center>

            ## Introduction - A Binary Classification Problem
            **Definition:** SMS spam detection is the task of classifying a text message as either legitimate (`Ham`) or unwanted promotional/fraudulent content (`Spam`) using NLP and machine learning.

            **Applications:** Useful for mobile inbox filtering, fraud prevention, telecom analytics, and automated moderation.
            """
        ),
        _markdown_cell(
            """
            ## Input & Output
            **Input:** An English SMS message

            **Output:** Predicted label (`Ham` or `Spam`)
            """
        ),
        _markdown_cell(
            """
            ## Example Messages

            | Sr. No. | Message (Input) | Label (Output) |
            | --- | --- | --- |
            | 1 | Hey, are we still meeting after class today? | Ham |
            | 2 | Congratulations! You have won a free prize. Call now! | Spam |
            | 3 | Please send me the assignment PDF when you can. | Ham |
            """
        ),
        _markdown_cell(
            """
            ## Dataset Source
            UCI Machine Learning Repository: SMS Spam Collection Data Set

            Source URL: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
            """
        ),
        _markdown_cell(
            """
            ## Table of Content

            - **Step 1:** Import Libraries
            - **Step 2:** Prepare the Dataset and Toy Sample
            - **Step 3:** Clean and Preprocess the Sample Data
            - **Step 4:** Split Data into Training and Testing Sets
            - **Step 5:** Perform TF-IDF Feature Extraction
            - **Step 6:** Train the Naive Bayes Model
            - **Step 7:** Evaluate the Model
            - **Step 8:** Test the Application Phase on Unseen Text
            - **Step 9:** Feedback and Possible Improvements
            """
        ),
        _markdown_cell("### Step 1: Import Libraries"),
        _code_cell(
            """
            import pandas as pd
            from IPython.display import Image, display

            from spam_pipeline import (
                CLEANED_TOY_DATASET_PATH,
                CONFUSION_MATRIX_PATH,
                DATASET_URL,
                FULL_DATASET_PATH,
                METRICS_PATH,
                MODEL_PATH,
                TOY_DATASET_PATH,
                VECTORIZER_PATH,
                predict_message,
                prepare_project_files,
                train_and_evaluate,
            )
            """
        ),
        _markdown_cell("### Step 2: Prepare the Dataset and Toy Sample"),
        _code_cell(
            """
            datasets = prepare_project_files(sample_size=100, random_state=42)
            full_dataset = datasets["full_dataset"]
            toy_dataset = datasets["toy_dataset"]

            print(f"Dataset source: {DATASET_URL}")
            print(f"Full dataset saved to: {FULL_DATASET_PATH.name}")
            print(f"Toy dataset saved to: {TOY_DATASET_PATH.name}")
            print(f"Total rows in full dataset: {len(full_dataset)}")
            print(f"Total rows in toy dataset: {len(toy_dataset)}")

            display(toy_dataset.head(10))
            """
        ),
        _code_cell(
            """
            print("Columns in the dataset:")
            print(full_dataset.columns.tolist())

            print("\\nLabel distribution in the full dataset:")
            display(full_dataset["LabelText"].value_counts().rename_axis("Label").reset_index(name="Count"))
            """
        ),
        _markdown_cell("### Step 3: Clean and Preprocess the Sample Data"),
        _code_cell(
            """
            cleaned_toy_dataset = datasets["cleaned_toy_dataset"]

            print(f"Cleaned sample saved to: {CLEANED_TOY_DATASET_PATH.name}")
            display(cleaned_toy_dataset.head(10))
            """
        ),
        _markdown_cell(
            """
            ### Steps 4, 5, 6, and 7:
            Split the cleaned sample, convert text into TF-IDF features, train the Naive Bayes model, and evaluate its performance.
            """
        ),
        _code_cell(
            """
            results = train_and_evaluate(cleaned_toy_dataset)

            print("Evaluation Metrics:")
            display(results["metrics_df"])

            print("\\nConfusion Matrix Table:")
            display(results["confusion_matrix_df"])

            print("\\nA few testing examples:")
            display(results["test_examples_df"].head(10))

            print(f"Saved model: {MODEL_PATH.name}")
            print(f"Saved vectorizer: {VECTORIZER_PATH.name}")
            print(f"Saved metrics JSON: {METRICS_PATH.name}")
            """
        ),
        _code_cell(
            """
            print("Confusion Matrix Plot:")
            display(Image(filename=str(CONFUSION_MATRIX_PATH)))
            """
        ),
        _markdown_cell("### Step 8: Execute the Application Phase"),
        _code_cell(
            """
            example_message = "Congratulations! You have won a free entry into our weekly prize draw. Reply CLAIM now."
            prediction = predict_message(example_message)

            application_df = pd.DataFrame(
                [
                    {
                        "Original Message": prediction["original_message"],
                        "Cleaned Message": prediction["cleaned_message"],
                        "Predicted Label": prediction["predicted_name"],
                        "Confidence": prediction["confidence"],
                    }
                ]
            )

            display(application_df)
            """
        ),
        _markdown_cell(
            """
            ### Step 9: Feedback and Possible Improvements

            - Collect user feedback from the deployed web form.
            - Increase training data beyond the 100-row toy sample for a stronger production model.
            - Compare Naive Bayes against Logistic Regression or Linear SVM.
            - Add lemmatization, class balancing, and threshold tuning for better spam recall.
            """
        ),
        _markdown_cell(
            """
            ## Conclusion

            This notebook demonstrates a complete NLP pipeline for **SMS spam detection from text**. It prepares a toy dataset, cleans the text, extracts TF-IDF features, trains a machine learning model, evaluates the model, and predicts the class of new unseen messages.
            """
        ),
    ]

    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python (Assignment4 NLP)",
            "language": "python",
            "name": kernel_name,
        },
        "language_info": {
            "name": "python",
            "version": "3.9",
        },
    }

    with NOTEBOOK_PATH.open("w", encoding="utf-8") as notebook_file:
        nbf.write(notebook, notebook_file)

    return NOTEBOOK_PATH


if __name__ == "__main__":
    write_notebook()
