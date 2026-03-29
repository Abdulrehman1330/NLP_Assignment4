from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from generate_notebook import NOTEBOOK_PATH, write_notebook
from spam_pipeline import prepare_project_files, train_and_evaluate

KERNEL_NAME = "assignment4_nlp_venv"
KERNEL_DISPLAY_NAME = "Python (Assignment4 NLP)"


def install_kernel() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ipykernel",
            "install",
            "--user",
            "--name",
            KERNEL_NAME,
            "--display-name",
            KERNEL_DISPLAY_NAME,
        ],
        check=True,
    )


def execute_notebook(notebook_path: Path) -> None:
    with notebook_path.open("r", encoding="utf-8") as notebook_file:
        notebook = nbformat.read(notebook_file, as_version=4)

    client = NotebookClient(
        notebook,
        timeout=600,
        kernel_name=KERNEL_NAME,
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    client.execute()

    with notebook_path.open("w", encoding="utf-8") as notebook_file:
        nbformat.write(notebook, notebook_file)


def main() -> None:
    datasets = prepare_project_files(sample_size=100, random_state=42)
    results = train_and_evaluate(datasets["cleaned_toy_dataset"])

    print("Prepared dataset files and trained model artifacts.")
    print(results["metrics_df"].to_string(index=False))

    install_kernel()
    notebook_path = write_notebook(kernel_name=KERNEL_NAME)
    execute_notebook(notebook_path)

    print(f"Executed notebook saved to: {notebook_path}")


if __name__ == "__main__":
    main()
