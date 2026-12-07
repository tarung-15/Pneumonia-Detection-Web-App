"""Check an actual multipart prediction through the local Vite proxy."""
import base64
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image


def main():
    base = "http://127.0.0.1:5173/"
    with urlopen(base, timeout=30) as response:
        assert b"PneumoAI" in response.read()
    with urlopen(base + "api/health/", timeout=30) as response:
        assert json.load(response)["ready"]
    sample = Path("ml_pipeline/data/demo.png").read_bytes()
    boundary = "PneumoAIVerification"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="test.png"\r\n'
            'Content-Type: image/png\r\n\r\n').encode() + sample + f"\r\n--{boundary}--\r\n".encode()
    request = Request(base + "api/predict/", data=body,
                      headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urlopen(request, timeout=120) as response:
        assert response.headers["Cache-Control"] == "no-store"
        result = json.load(response)
    assert result["prediction"] in {"Normal", "Pneumonia"} and 50 <= result["confidence"] <= 100
    with Image.open(io.BytesIO(base64.b64decode(result.pop("gradcam_image"), validate=True))) as image:
        assert image.format == "PNG"
        image.verify()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
