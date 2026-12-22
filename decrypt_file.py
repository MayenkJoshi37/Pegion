import os
import sys

from pegion.crypto import decrypt_file_bytes

ENCRYPTED_DIR = "E-Files"
KEYS_DIR = os.path.join(ENCRYPTED_DIR, "secret_keys")
DECRYPTED_DIR = "Decrypted-Files"


def decrypt_file(file_name: str):
    try:
        decrypted_data, original_ext = decrypt_file_bytes(file_name, ENCRYPTED_DIR, KEYS_DIR)
    except FileNotFoundError as exc:
        print(exc)
        return None
    except Exception as exc:
        print(f"Failed to decrypt: {exc}")
        return None

    os.makedirs(DECRYPTED_DIR, exist_ok=True)
    output_file = os.path.join(DECRYPTED_DIR, os.path.basename(file_name) + original_ext)
    with open(output_file, "wb") as df:
        df.write(decrypted_data)

    print(f"Decrypted file saved as: {output_file}")
    if hasattr(os, "startfile"):
        try:
            os.startfile(output_file)
        except OSError:
            pass
    return output_file


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python decrypt_file.py <filename_without_ext>")
    else:
        decrypt_file(sys.argv[1])
