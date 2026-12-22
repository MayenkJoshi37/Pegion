import os
from pathlib import Path

from cryptography.fernet import Fernet


def _safe_stem(file_name: str) -> str:
    stem = os.path.basename(file_name)
    if not stem or stem in (".", ".."):
        raise ValueError("Invalid file identifier")
    return stem


def generate_and_save_key(file_name: str, keys_dir: str) -> bytes:
    stem = _safe_stem(file_name)
    os.makedirs(keys_dir, exist_ok=True)
    key = Fernet.generate_key()
    with open(os.path.join(keys_dir, f"{stem}.key"), "wb") as f:
        f.write(key)
    return key


def load_key(file_name: str, keys_dir: str) -> bytes:
    stem = _safe_stem(file_name)
    with open(os.path.join(keys_dir, f"{stem}.key"), "rb") as f:
        return f.read()


def encrypt_file(file_path: str, encrypted_dir: str, keys_dir: str, file_name: str) -> str:
    stem = _safe_stem(file_name)
    os.makedirs(encrypted_dir, exist_ok=True)
    key = generate_and_save_key(stem, keys_dir)
    fernet = Fernet(key)

    with open(file_path, "rb") as f:
        data = f.read()

    encrypted_path = os.path.join(encrypted_dir, f"{stem}.enc")
    with open(encrypted_path, "wb") as f:
        f.write(fernet.encrypt(data))

    os.remove(file_path)
    return encrypted_path


def decrypt_file_bytes(file_name: str, encrypted_dir: str, keys_dir: str) -> tuple[bytes, str]:
    stem = _safe_stem(file_name)
    enc_path = Path(encrypted_dir) / f"{stem}.enc"
    key_path = Path(keys_dir) / f"{stem}.key"
    meta_path = Path(keys_dir) / f"{stem}.meta"

    if not (enc_path.exists() and key_path.exists() and meta_path.exists()):
        raise FileNotFoundError(f"Missing encrypted data, key, or metadata for '{stem}'")

    fernet = Fernet(key_path.read_bytes())
    decrypted = fernet.decrypt(enc_path.read_bytes())
    original_ext = meta_path.read_text(encoding="utf-8").strip()
    return decrypted, original_ext


def list_encrypted_documents(encrypted_dir: str) -> list[str]:
    root = Path(encrypted_dir)
    if not root.is_dir():
        return []
    return sorted(
        p.stem for p in root.glob("*.enc") if not p.stem.startswith("embeddings_for_")
    )
