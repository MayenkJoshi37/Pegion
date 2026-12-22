from functools import lru_cache
import json
import os

import chromadb
from cryptography.fernet import Fernet
from docx import Document
from flask import Flask, jsonify, request
from langchain_ollama import OllamaLLM
import markdown2
import pdfplumber
from sentence_transformers import SentenceTransformer
import torch
from werkzeug.utils import secure_filename

device = "cuda" if torch.cuda.is_available() else "cpu"

app = Flask(__name__, static_folder="static")

app.config["TEMP_FOLDER"] = "temp"
app.config["ENCRYPTED_FOLDER"] = "E-Files"
app.config["KEYS_FOLDER"] = os.path.join(app.config["ENCRYPTED_FOLDER"], "secret_keys")

os.makedirs(app.config["TEMP_FOLDER"], exist_ok=True)
os.makedirs(app.config["KEYS_FOLDER"], exist_ok=True)
os.makedirs(app.config["ENCRYPTED_FOLDER"], exist_ok=True)

EXT_TO_FOLDER = {
    ".pdf": app.config["TEMP_FOLDER"],
    ".txt": app.config["TEMP_FOLDER"],
    ".docx": app.config["TEMP_FOLDER"],
    ".jpg": app.config["TEMP_FOLDER"],
    ".png": app.config["TEMP_FOLDER"],
}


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


def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text += (page.extract_text() or "") + "\n"
    except Exception as e:
        text = f"Error extracting text from PDF: {e}"
    return text


def extract_text_from_txt(txt_path):
    try:
        with open(txt_path, "r", encoding="utf-8") as file:
            return file.read()
    except Exception as e:
        return f"Error extracting text from TXT: {e}"


def extract_text_from_docx(docx_path):
    try:
        doc = Document(docx_path)
        return "\n".join(para.text for para in doc.paragraphs)
    except Exception as e:
        return f"Error extracting text from DOCX: {e}"


def extract_text_from_image(image_path):
    try:
        prompt = f"""
        You are analyzing a medical image.

        - If the image contains text (like a prescription, report), extract all text clearly.
        - If it is a scan (like an X-ray, MRI, or CT), describe what can be observed.

        Analyze the attached image carefully.
        {image_path}
        """
        return get_llm().invoke(prompt).strip()
    except Exception as e:
        return f"Error generating caption: {e}"


def chunk_text_by_line(text):
    return [line.strip() for line in text.split("\n") if line.strip()]


def chunk_text_by_paragraph(text):
    return [para.strip() for para in text.split("\n\n") if para.strip()]


def add_document_to_db(text_chunks, source_filename):
    if not text_chunks:
        return
    embedding = get_embedding_model().encode(text_chunks).tolist()
    ids = [f"{source_filename}_{i}" for i in range(len(text_chunks))]
    get_collection().add(embeddings=embedding, documents=text_chunks, ids=ids)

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


def get_relevant_chunks(query, num_chunks):
    query_embedding = get_embedding_model().encode(query).tolist()
    result = get_collection().query(query_embeddings=[query_embedding], n_results=num_chunks)
    return [doc for sublist in result["documents"] for doc in sublist] or []


def generate_response(user_message, relevant_chunks):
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


def generate_and_save_key(file_name):
    key = Fernet.generate_key()
    key_path = os.path.join(app.config["KEYS_FOLDER"], f"{file_name}.key")
    with open(key_path, "wb") as f:
        f.write(key)
    return key


def load_key(file_name):
    key_path = os.path.join(app.config["KEYS_FOLDER"], f"{file_name}.key")
    with open(key_path, "rb") as f:
        return f.read()


def encrypt_file(file_path, encrypted_dir, file_name):
    key = generate_and_save_key(file_name)
    fernet = Fernet(key)

    with open(file_path, "rb") as f:
        data = f.read()

    encrypted_data = fernet.encrypt(data)
    encrypted_path = os.path.join(encrypted_dir, f"{file_name}.enc")
    with open(encrypted_path, "wb") as f:
        f.write(encrypted_data)

    os.remove(file_path)
    return encrypted_path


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


@app.route("/upload", methods=["POST"])
def upload_files():
    try:
        if "files[]" not in request.files:
            return jsonify({"error": "No files part"}), 400

        files = request.files.getlist("files[]")
        if not files or all(f.filename == "" for f in files):
            return jsonify({"error": "No files selected"}), 400

        uploaded_files = []
        unsupported_files = []

        for file in files:
            filename = secure_filename(file.filename)
            ext = os.path.splitext(filename)[1].lower()
            name_without_ext = os.path.splitext(filename)[0]

            if ext in EXT_TO_FOLDER:
                temp_save_path = os.path.join(EXT_TO_FOLDER[ext], filename)
                file.save(temp_save_path)

                if ext == ".pdf":
                    text = extract_text_from_pdf(temp_save_path)
                elif ext == ".txt":
                    text = extract_text_from_txt(temp_save_path)
                elif ext == ".docx":
                    text = extract_text_from_docx(temp_save_path)
                elif ext in (".png", ".jpg"):
                    text = extract_text_from_image(temp_save_path)
                else:
                    text = ""

                text_chunks = chunk_text_by_line(text)
                add_document_to_db(text_chunks, filename)

                encrypt_file(temp_save_path, app.config["ENCRYPTED_FOLDER"], name_without_ext)

                os.makedirs(app.config["KEYS_FOLDER"], exist_ok=True)
                meta_path = os.path.join(app.config["KEYS_FOLDER"], name_without_ext + ".meta")
                with open(meta_path, "w", encoding="utf-8") as meta_file:
                    meta_file.write(ext)

                uploaded_files.append(filename)
            else:
                unsupported_files.append(filename)

        if not uploaded_files:
            return jsonify({"message": "No valid documents processed.", "unsupported_files": unsupported_files}), 200

        return jsonify(
            {
                "message": "Files uploaded, processed, and encrypted successfully.",
                "files": uploaded_files,
                "unsupported_files": unsupported_files,
            }
        ), 200
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {e}"}), 500


@app.route("/chatbot", methods=["POST"])
def chatbot():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    relevant_chunks = get_relevant_chunks(user_message, 10)
    llm_output = generate_response(user_message, relevant_chunks)
    return jsonify({"response": llm_output})


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")
