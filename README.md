# Medical Multimodal AI Streamlit App

This project is a Streamlit application for chest X-ray report generation and medical question answering.

## Features

- Report Generation mode with MedGemma (`google/medgemma-1.5-4b-it`)
- Medical QA mode with image retrieval, FAISS search, and MedGemma answering
- Automatic GPU/CPU handling with `device_map="auto"`
- Cached model loading with `@st.cache_resource`
- Structured outputs and CSV downloads
- Defensive fallbacks when a ColPali/ColQwen2 retriever cannot be loaded

## Project Structure

```text
project/
├── app.py
├── generated_reports.csv
├── faiss_index.bin
├── embeddings.npy
├── qa_dataset.csv
├── requirements.txt
└── README.md
```

- `app.py`: Streamlit entrypoint with both modes, model loading, retrieval, and UI logic.
- `generated_reports.csv`: Local report corpus used as retrieved context.
- `faiss_index.bin`: Prebuilt FAISS index for nearest-neighbor lookup.
- `embeddings.npy`: Embedding matrix aligned with the FAISS index and report corpus.
- `qa_dataset.csv`: Example QA data preview and reference material.
- `requirements.txt`: Python dependencies.

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

## Notes

- MedGemma access may require accepting Google Health AI Developer Foundations terms on Hugging Face.
- The app first tries to load a ColPali/ColQwen2-style retriever from `colpali-engine`.
- If the retriever model cannot be loaded, the app falls back to deterministic local embeddings so the UI remains usable.
- For larger GPUs, `device_map="auto"` and the memory cap in the loader help reduce out-of-memory errors.

## Output Behavior

### Report Generation

- Upload a chest X-ray image.
- Generate a structured report with two sections:
  - Findings
  - Impression

### Medical QA

- Upload a chest X-ray image.
- Enter a question such as:
  - Is pneumothorax present?
  - Are surgical clips present?
  - Is pleural effusion present?
  - Is cardiomegaly present?
- The app retrieves similar reports through FAISS and returns one of:
  - Yes
  - No
  - Unknown

## Run Commands

```bash
python run_app.py
```

The first run creates a local `.venv`, installs dependencies once, and then launches Streamlit.

## GitHub Repo

This project is maintained in the Assignment2_DSAI413 repository.
