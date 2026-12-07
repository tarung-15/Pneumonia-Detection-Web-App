"""Load the evaluated local checkpoint once and serialize Grad-CAM calls."""
from threading import Lock
from time import perf_counter
import logging

from ml_pipeline.dataset import CLASSES, ROOT, transform
from ml_pipeline.images import decode, letterbox
from ml_pipeline.gradcam import explain, overlay
from ml_pipeline.model import build_model
import torch

logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self):
        self.model = None
        self.report = None
        self.lock = Lock()
        self.message = "Train DenseNet121, then restart the Django server."

    def load(self):
        path = ROOT / "models/densenet121_pneumonia.pth"
        if self.model is not None or not path.exists():
            return
        try:
            torch.set_num_threads(4)
            artifact = torch.load(path, map_location="cpu", weights_only=True)
            if artifact["classes"] != list(CLASSES) or not artifact["report"]["test_images"]:
                raise ValueError("Unexpected model metadata")
            model = build_model()
            model.load_state_dict(artifact["state_dict"], strict=True)
            self.report = artifact["report"]
            self.model = model.eval()
        except Exception as error:
            logger.error("DenseNet121 startup failed (%s)", type(error).__name__)
            self.message = "The checkpoint could not be loaded. Restore a verified trained checkpoint and restart."

    def predict(self, raw):
        image = decode(raw)
        letters, box = letterbox(image)
        tensor = transform()(letters).unsqueeze(0)
        start = perf_counter()
        index, score, heat = explain(self.model, tensor)
        latency = round((perf_counter() - start) * 1000)
        return dict(prediction=CLASSES[index], confidence=round(score*100, 4),
                    gradcam_image=overlay(image, heat, box), inference_ms=latency)


service = ModelService()
