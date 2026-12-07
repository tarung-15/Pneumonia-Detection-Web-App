"""Export aggregate ROC points from the evaluated checkpoint without tuning."""
import hashlib
import json
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from ml_pipeline.dataset import CLASSES, ROOT, Cohort
from ml_pipeline.model import build_model


def main():
    torch.set_num_threads(4)
    data = ROOT / "data"
    checkpoint = ROOT / "models/densenet121_pneumonia.pth"
    artifact = torch.load(checkpoint, weights_only=True, map_location="cpu")
    report = artifact["report"]
    if (artifact["classes"] != list(CLASSES)
            or report["cohort_seal_sha256"] != hashlib.sha256((data / "seal.json").read_bytes()).hexdigest()):
        raise ValueError("Checkpoint and cohort do not match")
    model = build_model().eval()
    model.load_state_dict(artifact["state_dict"])
    test = Cohort(data, "test")
    scores = []
    with torch.inference_mode():
        for images, _ in DataLoader(test, batch_size=8):
            scores.extend(model(images).softmax(1)[:, 1].tolist())
    saved = report["test"]
    auc = roc_auc_score(test.labels, scores)
    cells = confusion_matrix(test.labels, [score > .5 for score in scores], labels=[0, 1]).ravel()
    if abs(auc - saved["roc_auc"]) > 1e-6 or list(cells) != [saved[k] for k in ("tn", "fp", "fn", "tp")]:
        raise ValueError("ROC export does not reproduce the saved evaluation")
    fpr, tpr, _ = roc_curve(test.labels, scores)
    path = Path("frontend/src/model-roc.json")
    path.write_text(json.dumps({"points": list(zip(fpr.round(6), tpr.round(6)))},
                               separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Exported {len(fpr)} ROC points. Verified AUC {auc:.6f} and saved confusion counts.")


if __name__ == "__main__":
    main()
