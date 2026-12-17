"""Mengunduh dataset SMS Spam Bahasa Indonesia (Rahmi & Wibisono, 2016) dan memeriksa checksum."""
import hashlib
import urllib.request

from .config import DATA_DIR, DATA_PATH, DATA_SHA256, DATA_URL


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        print(f"Mengunduh dataset dari {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    digest = sha256(DATA_PATH)
    if digest != DATA_SHA256:
        raise SystemExit(f"Checksum tidak cocok: {digest}")
    print(f"Dataset siap: {DATA_PATH} (sha256 cocok)")


if __name__ == "__main__":
    main()
