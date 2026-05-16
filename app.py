from __future__ import annotations

import hashlib
import io
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import streamlit as st

try:
    import numpy as np
except Exception:
    np = None

try:
    import pandas as pd
except Exception:
    pd = None

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None

try:
    from transformers import AutoModelForImageTextToText, AutoProcessor
except Exception:
    AutoModelForImageTextToText = None
    AutoProcessor = None

try:
    import faiss  # type: ignore
except Exception:
    faiss = None


APP_DIR = Path(__file__).resolve().parent
REPORTS_CSV = APP_DIR / "generated_reports.csv"
FAISS_INDEX_FILE = APP_DIR / "faiss_index.bin"
EMBEDDINGS_FILE = APP_DIR / "embeddings.npy"
QA_DATASET_FILE = APP_DIR / "qa_dataset.csv"

MEDGEMMA_MODEL_ID = os.getenv("MEDGEMMA_MODEL_ID", "google/medgemma-1.5-4b-it")
RETRIEVER_MODEL_ID = os.getenv("COLPALI_MODEL_ID", "vidore/colqwen2-v1.0")


st.set_page_config(
    page_title="Medical Multimodal AI",
    page_icon="🩻",
    layout="wide",
)


@dataclass
class ModelBundle:
    processor: Any
    model: Any
    device: torch.device
    dtype: torch.dtype


@dataclass
class RetrievalBundle:
    index: Any
    reports: pd.DataFrame
    embeddings: np.ndarray
    faiss_dim: int
    backend_name: str
    model_bundle: Optional[ModelBundle]


def get_hugging_face_token() -> Optional[str]:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    return token.strip() if token else None


def summarize_medgemma_load_failure(exc: Exception) -> str:
    message = str(exc).strip()
    lowered = message.lower()

    if "401" in message or "403" in message or "unauthorized" in lowered or "forbidden" in lowered:
        return (
            "MedGemma could not be loaded because Hugging Face rejected the request. "
            "Set an access token in HF_TOKEN or HUGGING_FACE_HUB_TOKEN and make sure your account has accepted the model terms."
        )

    if "out of memory" in lowered or "cuda out of memory" in lowered or "mps" in lowered:
        return (
            "MedGemma could not be loaded because the available GPU or system memory is too small for the 4B model. "
            "Use a machine with more memory, free up RAM/VRAM, or point MEDGEMMA_MODEL_ID to a smaller compatible model."
        )

    if "cpu" in lowered and "memory" in lowered:
        return (
            "MedGemma could not be loaded because CPU-only loading ran out of memory. "
            "The 4B model usually needs substantially more free RAM than this environment has available."
        )

    if not get_hugging_face_token():
        return (
            "MedGemma could not be loaded. No Hugging Face token was found in HF_TOKEN or HUGGING_FACE_HUB_TOKEN, and the model may be gated."
        )

    return f"MedGemma could not be loaded: {message or exc.__class__.__name__}"


class NumpyL2Index:
    def __init__(self, embeddings: np.ndarray):
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.d = int(self.embeddings.shape[1])
        self.ntotal = int(self.embeddings.shape[0])
        self.metric_type = 1

    def search(self, queries: np.ndarray, top_k: int):
        query_matrix = np.asarray(queries, dtype=np.float32)
        differences = query_matrix[:, None, :] - self.embeddings[None, :, :]
        distances = np.sum(differences * differences, axis=2)
        indices = np.argsort(distances, axis=1)[:, :top_k]
        top_distances = np.take_along_axis(distances, indices, axis=1)
        return top_distances.astype(np.float32), indices.astype(np.int64)


def resolve_asset(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required asset: {path.name}")
    return path


def require_numpy() -> Any:
    if np is None:
        raise RuntimeError("numpy is not installed")
    return np


def require_pandas() -> Any:
    if pd is None:
        raise RuntimeError("pandas is not installed")
    return pd


def require_pillow() -> Any:
    if Image is None:
        raise RuntimeError("Pillow is not installed")
    return Image


@st.cache_data(show_spinner=False)
def load_reports_table() -> pd.DataFrame:
    pandas = require_pandas()
    numpy = require_numpy()
    frame = pandas.read_csv(resolve_asset(REPORTS_CSV))
    if "true_report" not in frame.columns:
        text_columns = [column for column in frame.columns if frame[column].dtype == object]
        if not text_columns:
            raise ValueError("generated_reports.csv must contain at least one text column")
        frame = frame.rename(columns={text_columns[0]: "true_report"})
    if "subject_id" not in frame.columns:
        frame["subject_id"] = numpy.arange(len(frame))
    return frame


@st.cache_data(show_spinner=False)
def load_qa_dataset() -> pd.DataFrame:
    pandas = require_pandas()
    frame = pandas.read_csv(resolve_asset(QA_DATASET_FILE))
    return frame


@st.cache_resource(show_spinner=False)
def load_faiss_index() -> Any:
    if faiss is None:
        raise RuntimeError("faiss is not available")
    return faiss.read_index(str(resolve_asset(FAISS_INDEX_FILE)))


@st.cache_data(show_spinner=False)
def load_embeddings() -> np.ndarray:
    numpy = require_numpy()
    return numpy.load(resolve_asset(EMBEDDINGS_FILE), mmap_mode="r")


def compute_dtype() -> torch.dtype:
    if torch is None:
        raise RuntimeError("torch is not installed")
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def build_max_memory() -> Optional[dict[str, str]]:
    if torch is None:
        return None
    if not torch.cuda.is_available():
        return None
    total_memory_bytes = torch.cuda.get_device_properties(0).total_memory
    gpu_memory_mib = int((total_memory_bytes * 0.86) / (1024 * 1024))
    return {"cuda:0": f"{max(gpu_memory_mib, 2048)}MiB", "cpu": "32GiB"}


def move_inputs_to_device(inputs: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if not hasattr(value, "to"):
            moved[key] = value
            continue
        if torch.is_tensor(value) and torch.is_floating_point(value):
            moved[key] = value.to(device=device, dtype=dtype)
        else:
            moved[key] = value.to(device=device)
    return moved


def normalize_answer(text: str) -> str:
    compact = re.sub(r"\s+", " ", text).strip().lower()
    if re.search(r"\bunknown\b", compact):
        return "Unknown"
    if re.search(r"\byes\b", compact):
        return "Yes"
    if re.search(r"\bno\b", compact):
        return "No"
    return "Unknown"


def extract_structured_report(raw_text: str) -> tuple[str, str, str]:
    cleaned = re.sub(r"\r\n?", "\n", raw_text).strip()
    findings_match = re.search(r"findings\s*:\s*(.*?)(?:\n\s*impression\s*:|\Z)", cleaned, flags=re.IGNORECASE | re.DOTALL)
    impression_match = re.search(r"impression\s*:\s*(.*)", cleaned, flags=re.IGNORECASE | re.DOTALL)

    if findings_match:
        findings = findings_match.group(1).strip()
    else:
        findings = cleaned

    if impression_match:
        impression = impression_match.group(1).strip()
    else:
        impression = ""

    if not findings:
        findings = cleaned

    formatted = f"Findings:\n{findings}\n\nImpression:\n{impression}".strip()
    return findings, impression, formatted


def token_hash_embedding(text: str, dim: int) -> np.ndarray:
    numpy = require_numpy()
    vector = numpy.zeros(dim, dtype=numpy.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        token_hash = int.from_bytes(digest, byteorder="little", signed=False)
        index = token_hash % dim
        sign = 1.0 if (token_hash >> 1) & 1 else -1.0
        vector[index] += sign
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector.astype(np.float32)


def image_hash_embedding(image: Image.Image, dim: int) -> np.ndarray:
    numpy = require_numpy()
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    digest = hashlib.blake2b(buffer.getvalue(), digest_size=16).digest()
    seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    rng = numpy.random.default_rng(seed)
    vector = rng.normal(size=dim).astype(numpy.float32)
    vector /= max(numpy.linalg.norm(vector), 1e-8)
    return vector


def compress_to_dimension(vector: torch.Tensor, target_dim: int) -> np.ndarray:
    if torch is None or F is None:
        raise RuntimeError("torch is not installed")
    if vector.ndim == 3:
        vector = vector.mean(dim=1)
    if vector.ndim == 2 and vector.shape[0] == 1:
        vector = vector.squeeze(0)
    if vector.ndim > 1:
        vector = vector.reshape(-1)
    if vector.numel() != target_dim:
        vector = F.adaptive_avg_pool1d(vector.float().view(1, 1, -1), target_dim).view(-1)
    vector = F.normalize(vector.float(), dim=0)
    return vector.detach().cpu().numpy().astype(np.float32)


def try_load_colpali_bundle() -> Optional[ModelBundle]:
    if torch is None:
        return None
    model_cls = None
    processor_cls = None
    try:
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        model_cls = ColQwen2
        processor_cls = ColQwen2Processor
    except Exception:
        try:
            from colpali_engine.models import ColPali, ColPaliProcessor

            model_cls = ColPali
            processor_cls = ColPaliProcessor
        except Exception:
            return None

    dtype = compute_dtype()
    model = model_cls.from_pretrained(
        RETRIEVER_MODEL_ID,
        torch_dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        max_memory=build_max_memory(),
    ).eval()
    processor = processor_cls.from_pretrained(RETRIEVER_MODEL_ID)
    device = next(model.parameters()).device
    return ModelBundle(processor=processor, model=model, device=device, dtype=dtype)


@st.cache_resource(show_spinner=False)
def load_retrieval_bundle() -> RetrievalBundle:
    embeddings = load_embeddings()
    reports = load_reports_table().copy()

    try:
        index = load_faiss_index()
    except Exception:
        index = NumpyL2Index(embeddings)

    faiss_dim = int(index.d)
    if embeddings.ndim != 2:
        raise ValueError("embeddings.npy must be a 2D array")
    if embeddings.shape[1] != faiss_dim:
        raise ValueError(
            f"Embedding dimension mismatch: embeddings.npy has {embeddings.shape[1]}, FAISS index expects {faiss_dim}"
        )

    row_count = min(len(reports), embeddings.shape[0], index.ntotal)
    reports = reports.iloc[:row_count].reset_index(drop=True)
    backend_name = "fallback-hash"
    model_bundle: Optional[ModelBundle] = None

    try:
        model_bundle = try_load_colpali_bundle()
        if model_bundle is not None:
            backend_name = RETRIEVER_MODEL_ID
    except Exception:
        model_bundle = None

    return RetrievalBundle(
        index=index,
        reports=reports,
        embeddings=embeddings,
        faiss_dim=faiss_dim,
        backend_name=backend_name,
        model_bundle=model_bundle,
    )


@st.cache_resource(show_spinner=False)
def load_medgemma_bundle(cache_key: str) -> tuple[Optional[ModelBundle], Optional[str]]:
    if torch is None or AutoModelForImageTextToText is None or AutoProcessor is None:
        return None, "MedGemma requires torch and transformers, but one or more of those packages is unavailable."
    try:
        dtype = compute_dtype()
        hf_token = get_hugging_face_token()
        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
        max_memory = build_max_memory()
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
        if hf_token:
            load_kwargs["token"] = hf_token
        model = AutoModelForImageTextToText.from_pretrained(
            MEDGEMMA_MODEL_ID,
            **load_kwargs,
        ).eval()
        processor_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if hf_token:
            processor_kwargs["token"] = hf_token
        processor = AutoProcessor.from_pretrained(MEDGEMMA_MODEL_ID, **processor_kwargs)
        device = next(model.parameters()).device
        return ModelBundle(processor=processor, model=model, device=device, dtype=dtype), None
    except Exception as exc:
        return None, summarize_medgemma_load_failure(exc)


def prepare_medgemma_inputs(bundle: ModelBundle, image: Image.Image, prompt: str) -> dict[str, Any]:
    image = image.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if hasattr(bundle.processor, "apply_chat_template"):
        batch = bundle.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        if hasattr(batch, "items"):
            batch = {key: value for key, value in batch.items()}
        return move_inputs_to_device(batch, bundle.device, bundle.dtype)

    batch = bundle.processor(text=prompt, images=image, return_tensors="pt")
    if hasattr(batch, "items"):
        batch = {key: value for key, value in batch.items()}
    return move_inputs_to_device(batch, bundle.device, bundle.dtype)


def generate_medgemma_text(bundle: ModelBundle, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
    inputs = prepare_medgemma_inputs(bundle, image=image, prompt=prompt)
    input_length = inputs["input_ids"].shape[-1] if "input_ids" in inputs else None
    with torch.inference_mode():
        output_ids = bundle.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
        )
    if input_length is not None and output_ids.ndim == 2 and output_ids.shape[-1] > input_length:
        generated_ids = output_ids[0][input_length:]
    else:
        generated_ids = output_ids[0]
    decoded = bundle.processor.decode(generated_ids, skip_special_tokens=True)
    return re.sub(r"\s+", " ", decoded).strip()


def encode_retrieval_text(bundle: RetrievalBundle, text: str) -> np.ndarray:
    if bundle.model_bundle is None:
        return token_hash_embedding(text, bundle.faiss_dim)
    try:
        processor = bundle.model_bundle.processor
        model = bundle.model_bundle.model
        batch = processor.process_queries([text]).to(model.device)
        with torch.inference_mode():
            query_embeddings = model(**batch)
        tensor = query_embeddings[0] if isinstance(query_embeddings, tuple) else query_embeddings
        return compress_to_dimension(tensor, bundle.faiss_dim)
    except Exception:
        return token_hash_embedding(text, bundle.faiss_dim)


def encode_retrieval_image(bundle: RetrievalBundle, image: Image.Image) -> np.ndarray:
    if bundle.model_bundle is None:
        return image_hash_embedding(image, bundle.faiss_dim)
    try:
        processor = bundle.model_bundle.processor
        model = bundle.model_bundle.model
        batch = processor.process_images([image.convert("RGB")]).to(model.device)
        with torch.inference_mode():
            image_embeddings = model(**batch)
        tensor = image_embeddings[0] if isinstance(image_embeddings, tuple) else image_embeddings
        return compress_to_dimension(tensor, bundle.faiss_dim)
    except Exception:
        return image_hash_embedding(image, bundle.faiss_dim)


def build_hybrid_query_vector(bundle: RetrievalBundle, image: Image.Image, question: str) -> np.ndarray:
    image_vector = encode_retrieval_image(bundle, image)
    text_vector = encode_retrieval_text(bundle, question)
    combined = 0.65 * image_vector + 0.35 * text_vector
    norm = np.linalg.norm(combined)
    if norm > 0:
        combined /= norm
    return combined.astype(np.float32)


def search_reports(bundle: RetrievalBundle, query_vector: np.ndarray, top_k: int = 5) -> pd.DataFrame:
    pandas = require_pandas()
    query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
    scores, indices = bundle.index.search(query, top_k)
    rows: list[dict[str, Any]] = []
    for rank, (score, index) in enumerate(zip(scores[0], indices[0]), start=1):
        if index < 0 or index >= len(bundle.reports):
            continue
        row = bundle.reports.iloc[int(index)]
        rows.append(
            {
                "rank": rank,
                "score": float(score),
                "subject_id": row.get("subject_id", index),
                "report": row.get("true_report", ""),
            }
        )
    return pandas.DataFrame(rows)


def format_retrieved_context(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No retrieved context was returned."
    chunks = []
    for _, row in frame.iterrows():
        chunks.append(f"[{int(row['rank'])}] score={row['score']:.4f} subject_id={row['subject_id']}\n{row['report']}")
    return "\n\n".join(chunks)


def render_download_button(label: str, frame: pd.DataFrame, file_name: str) -> None:
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    st.download_button(label, data=csv_bytes, file_name=file_name, mime="text/csv", use_container_width=True)


def report_page(bundle: Optional[ModelBundle], bundle_error: Optional[str]) -> None:
    st.header("Radiology Report Generation")
    st.write("Upload a chest X-ray image and generate a structured radiology report.")

    uploaded_file = st.file_uploader("Chest X-ray image", type=["png", "jpg", "jpeg"], key="report_image")
    if uploaded_file is not None:
        pillow = require_pillow()
        image = pillow.open(uploaded_file).convert("RGB")
        st.image(image, caption=uploaded_file.name, use_container_width=True)

    if st.button("Generate Report", type="primary", use_container_width=True, disabled=bundle is None or uploaded_file is None):
        if bundle is None:
            st.error(bundle_error or "MedGemma could not be loaded.")
            return
        if uploaded_file is None:
            st.warning("Upload an image first.")
            return

        prompt = (
            "Generate a structured chest X-ray radiology report. "
            "Return only two sections with these exact labels: Findings and Impression. "
            "Be concise, clinically grounded, and do not add disclaimers or extra headings."
        )

        try:
            with st.spinner("Generating report with MedGemma..."):
                raw_text = generate_medgemma_text(bundle, image, prompt, max_new_tokens=256)
                findings, impression, _formatted_report = extract_structured_report(raw_text)

            st.subheader("Structured Report")
            st.markdown(f"**Findings**\n\n{findings or 'Not provided.'}")
            st.markdown(f"**Impression**\n\n{impression or 'Not provided.'}")

            result_frame = pd.DataFrame(
                [
                    {
                        "mode": "Report Generation",
                        "file_name": uploaded_file.name,
                        "findings": findings,
                        "impression": impression,
                        "raw_output": raw_text,
                    }
                ]
            )
            render_download_button("Download report as CSV", result_frame, "radiology_report.csv")
            st.session_state["last_report_result"] = result_frame
        except RuntimeError as exc:
            st.error(f"Generation failed: {exc}")


def qa_page(retrieval_bundle: RetrievalBundle, medgemma_bundle: Optional[ModelBundle], medgemma_error: Optional[str]) -> None:
    st.header("Medical Question Answering")
    st.write("Upload a chest X-ray, ask a binary question, retrieve similar reports, and get a constrained answer.")

    uploaded_file = st.file_uploader("Chest X-ray image", type=["png", "jpg", "jpeg"], key="qa_image")
    question = st.text_input(
        "Question",
        value="Is pneumothorax present?",
        placeholder="Is pneumothorax present?",
    )
    top_k = st.slider("Retrieved reports", min_value=1, max_value=8, value=3, step=1)

    if uploaded_file is not None:
        pillow = require_pillow()
        image = pillow.open(uploaded_file).convert("RGB")
        st.image(image, caption=uploaded_file.name, use_container_width=True)
    else:
        image = None

    if st.button("Answer Question", type="primary", use_container_width=True, disabled=image is None or not question.strip()):
        if image is None:
            st.warning("Upload an image first.")
            return
        if not question.strip():
            st.warning("Enter a question first.")
            return
        if medgemma_bundle is None:
            st.error(medgemma_error or "MedGemma could not be loaded.")
            return

        try:
            with st.spinner("Building retrieval query..."):
                query_vector = build_hybrid_query_vector(retrieval_bundle, image, question)
                retrieved_frame = search_reports(retrieval_bundle, query_vector, top_k=top_k)
                retrieved_context = format_retrieved_context(retrieved_frame)

            answer_prompt = (
                "You are answering a chest X-ray question. Use the image and the retrieved reports. "
                "Return exactly one word: Yes, No, or Unknown. "
                "If evidence is insufficient or conflicting, return Unknown. "
                f"Question: {question.strip()}\n\n"
                f"Retrieved reports:\n{retrieved_context}"
            )

            with st.spinner("Generating final answer with MedGemma..."):
                raw_answer = generate_medgemma_text(medgemma_bundle, image, answer_prompt, max_new_tokens=16)
                final_answer = normalize_answer(raw_answer)

            st.subheader("Retrieved Context")
            if retrieved_frame.empty:
                st.info("No retrieved rows were returned from FAISS.")
            else:
                st.dataframe(retrieved_frame, use_container_width=True, hide_index=True)

            st.subheader("Final Answer")
            st.markdown(f"### {final_answer}")

            result_frame = pd.DataFrame(
                [
                    {
                        "mode": "Medical QA",
                        "file_name": uploaded_file.name,
                        "question": question,
                        "answer": final_answer,
                        "retrieval_backend": retrieval_bundle.backend_name,
                        "retrieved_context": retrieved_context,
                        "raw_model_answer": raw_answer,
                    }
                ]
            )
            render_download_button("Download QA result as CSV", result_frame, "medical_qa_result.csv")
            st.session_state["last_qa_result"] = result_frame
        except RuntimeError as exc:
            st.error(f"Question answering failed: {exc}")


def render_sidebar(retrieval_bundle: RetrievalBundle, medgemma_bundle: Optional[ModelBundle], medgemma_error: Optional[str]) -> str:
    with st.sidebar:
        st.title("Medical Multimodal AI")
        st.caption("MedGemma + ColPali/FAISS for chest X-ray report generation and question answering.")
        st.markdown("---")
        mode = st.radio("Mode", ["Report Generation", "Medical QA"], index=0)
        st.markdown("---")
        st.subheader("Runtime")
        st.write(f"MedGemma: {MEDGEMMA_MODEL_ID}")
        st.write(f"Retrieval backend: {retrieval_bundle.backend_name}")
        st.write(f"FAISS dimension: {retrieval_bundle.faiss_dim}")
        st.write(f"Reports loaded: {len(retrieval_bundle.reports)}")
        if medgemma_bundle is None:
            st.warning("MedGemma is not loaded in this session.")
            if medgemma_error:
                st.caption(medgemma_error)
        elif retrieval_bundle.model_bundle is None:
            st.info("ColPali/ColQwen2 retrieval model not loaded. The app will fall back to deterministic hashing for retrieval.")
        return mode


def render_data_preview() -> None:
    if pd is None:
        st.info("Data preview is unavailable until pandas is installed.")
        return
    with st.expander("Local data preview", expanded=False):
        reports = load_reports_table().head(5)
        qa_dataset = load_qa_dataset().head(5)
        col_left, col_right = st.columns(2)
        with col_left:
            st.caption("generated_reports.csv")
            st.dataframe(reports, use_container_width=True, hide_index=True)
        with col_right:
            st.caption("qa_dataset.csv")
            st.dataframe(qa_dataset, use_container_width=True, hide_index=True)


def main() -> None:
    st.title("Medical Multimodal AI for Chest X-rays")
    st.write(
        "This app provides two modes: structured radiology report generation and retrieval-augmented medical question answering."
    )

    if not REPORTS_CSV.exists() or not FAISS_INDEX_FILE.exists() or not EMBEDDINGS_FILE.exists() or not QA_DATASET_FILE.exists():
        st.error("One or more required data files are missing from the project directory.")
        st.stop()

    with st.spinner("Loading local assets and cached models..."):
        retrieval_bundle = load_retrieval_bundle()
        token = get_hugging_face_token() or ""
        medgemma_cache_key = f"{MEDGEMMA_MODEL_ID}:{hashlib.blake2b(token.encode('utf-8'), digest_size=8).hexdigest()}"
        medgemma_bundle, medgemma_error = load_medgemma_bundle(medgemma_cache_key)

    render_data_preview()
    mode = render_sidebar(retrieval_bundle, medgemma_bundle, medgemma_error)

    if mode == "Report Generation":
        report_page(medgemma_bundle, medgemma_error)
    else:
        qa_page(retrieval_bundle, medgemma_bundle, medgemma_error)


if __name__ == "__main__":
    main()