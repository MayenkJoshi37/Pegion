# Pegion

Local-first medical document assistant with Fernet file encryption, ChromaDB vector indexing, and Ollama-powered Q&A.

Uploaded medical reports (`.pdf`, `.txt`, `.docx`, images) are parsed into chunks, indexed locally in ChromaDB using `all-MiniLM-L6-v2` embeddings, and encrypted on disk with per-file Fernet keys.

## Architecture

```mermaid
flowchart LR
    A[Upload Report] --> B[Extract Text - PDF/DOCX/TXT/Image]
    B --> C[SentenceTransformer Embeddings]
    C --> D[(ChromaDB)]
    B --> E[Fernet Encryption]
    E --> F[E-Files/*.enc + secret_keys/*.key]
    G[Patient Chat] --> H[Retrieve Chunks]
    D --> H
    H --> I[Ollama Local LLM]
```

## Setup

Prerequisites: Python 3.10+ and [Ollama](https://ollama.com/) running locally (`ollama pull llama3.2:1b`).

```bash
git clone https://github.com/MayenkJoshi37/Pegion.git
cd Pegion

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py
```

Or use the Conda environment (`environment.yml`).

## Usage

- Web portal: start `python app.py` and visit `http://127.0.0.1:5000/`.
  - `POST /upload` — ingest documents (`files[]`, optional `patientId`), index into ChromaDB, and store encrypted `.enc` copies in `E-Files/`.
  - `GET /files` — list encrypted documents available in the vault.
  - `POST /chatbot` — query uploaded medical context (`{"message": "...", "patientId": "..."}`).
- Decrypt stored files locally via CLI:

```bash
python decrypt_file.py <filename_without_ext>
```

Decrypted files are written to `Decrypted-Files/` using the original extension saved in `E-Files/secret_keys/<name>.meta`.

## License

[MIT](LICENSE)
