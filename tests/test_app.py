from pathlib import Path
from unittest.mock import patch

import app as pegion_app


def test_encrypt_and_decrypt_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setitem(pegion_app.app.config, "KEYS_FOLDER", str(tmp_path / "keys"))
    (tmp_path / "keys").mkdir()
    enc_dir = tmp_path / "enc"
    enc_dir.mkdir()

    src = tmp_path / "sample.txt"
    src.write_text("blood pressure normal", encoding="utf-8")

    enc_path = Path(pegion_app.encrypt_file(str(src), str(enc_dir), "sample"))
    assert enc_path.exists()
    assert not src.exists()

    key = pegion_app.load_key("sample")
    from cryptography.fernet import Fernet

    assert Fernet(key).decrypt(enc_path.read_bytes()) == b"blood pressure normal"


def test_chunk_text_by_line():
    chunks = pegion_app.chunk_text_by_line("line one\n\n  line two  \n")
    assert chunks == ["line one", "line two"]


def test_health_and_chatbot_validation():
    client = pegion_app.app.test_client()
    assert client.get("/health").status_code == 200
    assert client.post("/chatbot", json={}).status_code == 400

    with (
        patch.object(pegion_app, "get_relevant_chunks", return_value=["Hemoglobin: 14.2 g/dL"]),
        patch.object(pegion_app, "generate_response", return_value="<p>Normal range.</p>"),
    ):
        res = client.post("/chatbot", json={"message": "Is my hemoglobin normal?"})
    assert res.status_code == 200
    assert "Normal range." in res.json["response"]
