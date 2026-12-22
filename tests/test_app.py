from io import BytesIO
from pathlib import Path
import sys
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app as pegion_app
from pegion.crypto import decrypt_file_bytes, list_encrypted_documents


def test_encrypt_decrypt_roundtrip_and_listing(tmp_path, monkeypatch):
    enc_dir = tmp_path / "enc"
    keys_dir = enc_dir / "secret_keys"
    enc_dir.mkdir()
    keys_dir.mkdir()
    monkeypatch.setitem(pegion_app.app.config, "ENCRYPTED_FOLDER", str(enc_dir))
    monkeypatch.setitem(pegion_app.app.config, "KEYS_FOLDER", str(keys_dir))

    src = tmp_path / "report.txt"
    src.write_text("blood pressure normal", encoding="utf-8")

    enc_path = Path(pegion_app.encrypt_file(str(src), str(enc_dir), "report"))
    assert enc_path.exists()
    assert not src.exists()

    (keys_dir / "report.meta").write_text(".txt", encoding="utf-8")
    raw, ext = decrypt_file_bytes("report", str(enc_dir), str(keys_dir))
    assert raw == b"blood pressure normal"
    assert ext == ".txt"
    assert list_encrypted_documents(str(enc_dir)) == ["report"]


def test_upload_with_patient_id_and_files_endpoint(tmp_path, monkeypatch):
    enc_dir = tmp_path / "enc"
    keys_dir = enc_dir / "secret_keys"
    temp_dir = tmp_path / "temp"
    for d in (enc_dir, keys_dir, temp_dir):
        d.mkdir(parents=True)

    monkeypatch.setitem(pegion_app.app.config, "TEMP_FOLDER", str(temp_dir))
    monkeypatch.setitem(pegion_app.app.config, "ENCRYPTED_FOLDER", str(enc_dir))
    monkeypatch.setitem(pegion_app.app.config, "KEYS_FOLDER", str(keys_dir))

    client = pegion_app.app.test_client()
    with patch.object(pegion_app, "add_document_to_db") as mock_add:
        res = client.post(
            "/upload",
            data={"patientId": "patient1", "files[]": (BytesIO(b"HbA1c 5.4%"), "lab.txt")},
            content_type="multipart/form-data",
        )

    assert res.status_code == 200
    assert res.json["patient_id"] == "patient1"
    mock_add.assert_called_once()
    files_res = client.get("/files")
    assert files_res.status_code == 200
    assert files_res.json["files"] == ["lab"]


def test_health_and_chatbot_validation():
    client = pegion_app.app.test_client()
    assert client.get("/health").status_code == 200
    assert client.post("/chatbot", json={}).status_code == 400

    with (
        patch.object(pegion_app, "get_relevant_chunks", return_value=["Hemoglobin: 14.2 g/dL"]),
        patch.object(pegion_app, "generate_response", return_value="<p>Normal range.</p>"),
    ):
        res = client.post("/chatbot", json={"message": "Is my hemoglobin normal?", "patientId": "patient1"})
    assert res.status_code == 200
    assert "Normal range." in res.json["response"]
