# Generative-AI-Based-Job-Advertisement-Information-Extraction

A lightweight template README for publishing this repo cleanly. It assumes the project extracts structured fields (e.g., salary, seniority, work arrangement) from job ads using Transformer models.

# Environment

* Python 3.8–3.11
* GPU recommended (e.g., NVIDIA T4/V100/A100). Make sure your PyTorch build matches your CUDA version.
* Install dependencies:

```bash
pip install -r requirements.txt
```

# Data availability

The dataset used for development is **private** and cannot be shared. All Google Drive–specific file paths (e.g., `/content/drive/MyDrive/...`) were replaced by a placeholder directory variable.

Use a single variable to point to your data folder:

```python
# Example used throughout the codebase
data_dir = "PATH_TO_YOUR_DATA"  # change this to your own folder

# Example file reads
salary_train = pd.read_csv(f"{data_dir}/salary_labelled_development_set.csv")
salary_test = pd.read_csv(f"{data_dir}/salary_labelled_test_set.csv")
seniority_train = pd.read_csv(f"{data_dir}/seniority_labelled_development_set.csv")
seniority_test = pd.read_csv(f"{data_dir}/seniority_labelled_test_set.csv")
seniority_train_remap = pd.read_csv(f"{data_dir}/seniority_labelled_development_set_remapped.csv")
work_train = pd.read_csv(f"{data_dir}/work_arrangements_development_set.csv")
work_test = pd.read_csv(f"{data_dir}/work_arrangements_test_set.csv")
unlabelled_data = pd.read_csv(f"{data_dir}/unlabelled_development_set.csv")
seniority_rag = pd.read_csv(f"{data_dir}/seniority_with_rag_feature.csv")
seniority_selfsummary = pd.read_csv(f"{data_dir}/seniority_with_selfsummary.csv")
```

Expected folder layout (example):

```
PATH_TO_YOUR_DATA/
├── salary_labelled_development_set.csv
├── salary_labelled_test_set.csv
├── seniority_labelled_development_set.csv
├── seniority_labelled_test_set.csv
├── seniority_labelled_development_set_remapped.csv
├── work_arrangements_development_set.csv
├── work_arrangements_test_set.csv
├── unlabelled_development_set.csv
├── seniority_with_rag_feature.csv
└── seniority_with_selfsummary.csv
```

# Colab origin

This project was originally prototyped in **Google Colab**. If you see remnants like `drive.mount(...)` or `/content/...` paths, remove them and rely on `data_dir` instead. Colab’s default GPU differs from local setups; consider tuning batch size and sequence length to fit your hardware.

# Quick start

1. Clone the repo and create a virtual environment (optional but recommended).
2. Install dependencies with `pip install -r requirements.txt`.
3. Place your datasets as shown above and set `data_dir` in your scripts/notebooks.
4. Run training/evaluation scripts (examples; adapt to your filenames):

# Notes

* Models: code references Hugging Face Transformers (e.g., BERT / AutoModelForSequenceClassification).
* Metrics: accuracy, precision, recall, F1, and `classification_report`.
* Reproducibility: set seeds if you need deterministic runs; GPU determinism may vary by backend.

## Data note

The original dataset is **private**. The notebook uses a configurable path variable:

```python
data_dir = "PATH_TO_YOUR_DATA"  # update this to your own folder
```

If you do not have access to the private data, you can still open the notebook and read the code; cells that require data will be clearly marked.


# requirements.txt

```
pandas>=1.5.0
numpy>=1.21.0
torch>=1.10.0
transformers>=4.20.0
scikit-learn>=1.0.0
tqdm>=4.64.0
```

> If you use a CUDA-enabled PyTorch build, pick the wheel that matches your CUDA version (see PyTorch installation guide).
