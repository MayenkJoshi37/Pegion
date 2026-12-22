from functools import lru_cache
import json
import os
from typing import Optional

import chromadb
from flask import Flask, jsonify, request
from langchain_ollama import OllamaLLM
import markdown2
from sentence_transformers import SentenceTransformer
import torch
from werkzeug.utils import secure_filename

from pegion.crypto import (
    encrypt_file as _encrypt_file,
    list_encrypted_documents,
    load_key as _load_key,
)
from pegion.extractors import chunk_text_by_line, extract_text

device = "cuda" if torch.cuda.is_available() else "cpu"

app = Flask(__name__, static_folder="static")
app.config["TEMP_FOLDER"] = "temp"
app.config["ENCRYPTED_FOLDER"] = "E-Files"
app.config["KEYS_FOLDER"] = os.path.join(app.config["ENCRYPTED_FOLDER"], "secret_keys")

for folder in (app.config["TEMP_FOLDER"], app.config["ENCRYPTED_FOLDER"], app.config["KEYS_FOLDER"]):
    os.makedirs(folder, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx", ".jpg", ".jpeg", ".png"}


@lru_cache(maxsize=1)
def get_llm():
    return OllamaLLM(model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"))


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2", device=device)


@lru_cache(maxsize=1)
def get_collection():
    vector_db = chromadb.PersistentClient(path="./chroma_db")
    return vector_db.get_or_create_collection(
        name="document_chunks",
        metadata={"hnsw:space": "cosine"},
    )


def encrypt_file(file_path: str, encrypted_dir: str, file_name: str) -> str:
    return _encrypt_file(file_path, encrypted_dir, app.config["KEYS_FOLDER"], file_name)


def load_key(file_name: str) -> bytes:
    return _load_key(file_name, app.config["KEYS_FOLDER"])


def add_document_to_db(text_chunks: list[str], source_filename: str, patient_id: Optional[str] = None) -> None:
    if not text_chunks:
        return
    embedding = get_embedding_model().encode(text_chunks).tolist()
    prefix = f"{patient_id}_" if patient_id else ""
    ids = [f"{prefix}{source_filename}_{i}" for i in range(len(text_chunks))]
    metadatas = [{"source": source_filename, **({"patient_id": patient_id} if patient_id else {})} for _ in text_chunks]
    get_collection().add(embeddings=embedding, documents=text_chunks, ids=ids, metadatas=metadatas)

    log_filename = f"embeddings_for_{secure_filename(source_filename)}.json"
    log_filepath = os.path.join(app.config["TEMP_FOLDER"], log_filename)
    db_log = [
        {"id": doc_id, "chunk": chunk, "embedding": emb}
        for doc_id, chunk, emb in zip(ids, text_chunks, embedding)
    ]
    with open(log_filepath, "w", encoding="utf-8") as f:
        json.dump(db_log, f, indent=4)

    name_without_ext = os.path.splitext(log_filename)[0]
    encrypt_file(log_filepath, app.config["ENCRYPTED_FOLDER"], name_without_ext)

    meta_path = os.path.join(app.config["KEYS_FOLDER"], name_without_ext + ".meta")
    with open(meta_path, "w", encoding="utf-8") as meta_file:
        meta_file.write(".json")


def get_relevant_chunks(query: str, num_chunks: int = 10, patient_id: Optional[str] = None) -> list[str]:
    query_embedding = get_embedding_model().encode(query).tolist()
    kwargs = {"query_embeddings": [query_embedding], "n_results": num_chunks}
    if patient_id:
        kwargs["where"] = {"patient_id": patient_id}
    result = get_collection().query(**kwargs)
    return [doc for sublist in result.get("documents", []) for doc in sublist] or []


def generate_response(user_message: str, relevant_chunks: list[str]) -> str:
    context = "\n\n".join(relevant_chunks) if relevant_chunks else "No relevant documents found."
    prompt = f"""
    You are a smart, polite, and professional AI medical assistant helping patients understand their medical documents.
    Simplify complex medical language based on the uploaded reports and always recommend consulting a doctor for serious findings.

    Respond using Markdown formatting (# headings, - bullets, **bold** key terms).

    Context:
    {context}

    User's Query:
    {user_message}

    Response:
    """
    response = get_llm().invoke(prompt)
    return markdown2.markdown(response, extras=["strip"])


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/login")
def login():
    return app.send_static_file("login.html")


@app.route("/doctor")
def doctor_dashboard():
    return app.send_static_file("doctor.html")


@app.route("/patient")
def patient_dashboard():
    return app.send_static_file("patient.html")


@app.route("/chat")
def chat():
    return app.send_static_file("chat.html")


@app.route("/files", methods=["GET"])
def list_files():
    return jsonify({"files": list_encrypted_documents(app.config["ENCRYPTED_FOLDER"])})


@app.route("/upload", methods=["POST"])
def upload_files():
    try:
        if "files[]" not in request.files:
            return jsonify({"error": "No files part"}), 400

        files = request.files.getlist("files[]")
        if not files or all(f.filename == "" for f in files):
            return jsonify({"error": "No files selected"}), 400

        patient_id = (request.form.get("patientId") or "").strip() or None
        uploaded_files = []
        unsupported_files = []

        for file in files:
            filename = secure_filename(file.filename)
            ext = os.path.splitext(filename)[1].lower()
            name_without_ext = os.path.splitext(filename)[0]

            if ext not in ALLOWED_EXTENSIONS:
                unsupported_files.append(filename)
                continue

            temp_save_path = os.path.join(app.config["TEMP_FOLDER"], filename)
            file.save(temp_save_path)

            text = extract_text(temp_save_path, ext)
            text_chunks = chunk_text_by_line(text)
            add_document_to_db(text_chunks, filename, patient_id=patient_id)

            encrypt_file(temp_save_path, app.config["ENCRYPTED_FOLDER"], name_without_ext)

            os.makedirs(app.config["KEYS_FOLDER"], exist_ok=True)
            meta_path = os.path.join(app.config["KEYS_FOLDER"], name_without_ext + ".meta")
            with open(meta_path, "w", encoding="utf-8") as meta_file:
                meta_file.write(ext)

            uploaded_files.append(filename)

        if not uploaded_files:
            return jsonify({"message": "No valid documents processed.", "unsupported_files": unsupported_files}), 200

        return jsonify(
            {
                "message": "Files uploaded, processed, and encrypted successfully.",
                "files": uploaded_files,
                "unsupported_files": unsupported_files,
                "patient_id": patient_id,
            }
        ), 200
    except Exception as exc:
        return jsonify({"error": f"Unexpected error: {exc}"}), 500


@app.route("/chatbot", methods=["POST"])
def chatbot():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    patient_id = (data.get("patientId") or "").strip() or None

    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    relevant_chunks = get_relevant_chunks(user_message, 10, patient_id=patient_id)
    llm_output = generate_response(user_message, relevant_chunks)
    return jsonify({"response": llm_output})


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")
