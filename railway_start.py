"""Start the live app with optional private checkpoint delivery."""
import hashlib
import os
from pathlib import Path
import tempfile


def prepare_model():
    url = os.getenv("MODEL_URL")
    path = Path(os.environ.setdefault("MODEL_PATH", "recognizer_150_final.pt"))
    if not url:
        if not path.is_file():
            print("No checkpoint configured. UI only. Set MODEL_URL and MODEL_SHA256.")
        return
    import requests
    expected = os.getenv("MODEL_SHA256", "").strip().lower()
    if not url.startswith("https://") or len(expected) != 64:
        raise RuntimeError("Set an HTTPS MODEL_URL and a trusted MODEL_SHA256.")
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        target = Path(folder) / "checkpoint"
        digest = hashlib.sha256()
        try:
            with requests.get(url, stream=True, timeout=(10, 90)) as response:
                response.raise_for_status()
                with target.open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        digest.update(chunk)
                        output.write(chunk)
        except requests.RequestException:
            raise RuntimeError("Checkpoint download failed. Check MODEL_URL.") from None
        if digest.hexdigest() != expected:
            raise RuntimeError("Checkpoint does not match MODEL_SHA256.")
        target.replace(path)


if __name__ == "__main__":
    import uvicorn
    if os.getenv("RAILWAY_PUBLIC_DOMAIN"):
        os.environ.setdefault("PUBLIC_ORIGIN", "https://" + os.environ["RAILWAY_PUBLIC_DOMAIN"])
    prepare_model()
    uvicorn.run("live_server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
