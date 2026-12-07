import base64
import io
import os
import sys
from pathlib import Path

import django
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "pneumonia_api.settings")
django.setup()

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from rest_framework.test import APIClient
from predictor.ml_service import service
from ml_pipeline.dataset import transform
from ml_pipeline.images import decode, letterbox
from ml_pipeline.gradcam import explain, overlay
from ml_pipeline.model import build_model


def png():
    buf = io.BytesIO()
    Image.new("L", (80, 48), 136).save(buf, format="PNG")
    return buf.getvalue()


def test_gradcam_shape_and_overlay():
    torch.set_num_threads(2)
    source = decode(png())
    image, box = letterbox(source)
    tensor = transform()(image).unsqueeze(0)
    model = build_model().eval()
    index, score, heat = explain(model, tensor)
    assert index in {0, 1} and .5 <= score <= 1
    assert heat.shape == (7, 7) and np.isfinite(heat).all()
    assert not model.features.denseblock1.denselayer1.conv1.weight.requires_grad
    with Image.open(io.BytesIO(base64.b64decode(overlay(source, heat, box)))) as rendered:
        assert rendered.size == (80, 48)


@override_settings(ALLOWED_HOSTS=["testserver"])
def test_multipart_and_missing_checkpoint(monkeypatch):
    client = APIClient()
    data = lambda: {"image": SimpleUploadedFile("sample.png", png(), content_type="image/png")}
    monkeypatch.setattr(service, "model", None)
    assert client.get("/api/health/").json()["ready"] is False
    assert client.post("/api/predict/", data(), format="multipart").status_code == 503
    assert client.post("/api/predict/", data(), format="multipart",
                       REMOTE_ADDR="192.0.2.10").status_code == 403
    monkeypatch.setattr(service, "model", object())
    broken = SimpleUploadedFile("bad.png", b"invalid", content_type="image/png")
    assert client.post("/api/predict/", {"image":broken}, format="multipart").status_code == 400
    monkeypatch.setattr(service, "predict", lambda raw: {"prediction": "Normal",
                       "confidence": 86., "gradcam_image": "test"})
    response = client.post("/api/predict/", data(), format="multipart")
    assert response.status_code == 200 and response.json()["prediction"] == "Normal"
    assert response["Cache-Control"] == "no-store"
