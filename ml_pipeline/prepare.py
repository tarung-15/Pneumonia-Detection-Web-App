"""Build filename-grouped, exact-deduplicated manifests from the Kaggle ZIP."""
import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .images import decode, letterbox

ROOT = Path(__file__).resolve().parent


def group_name(filename):
    match = re.fullmatch(r"(person\d+)_.+\.jpe?g|(?:NORMAL2-)?IM-(\d+)-.+\.jpe?g",
                         filename, re.IGNORECASE)
    if not match:
        raise ValueError(f"Unrecognized filename: {filename}")
    return f"person-{int(match[1][6:])}" if match[1] else f"normal-{int(match[2])}"


def prepare(archive_path, output):
    if (output / "seal.json").exists() or (output / "images").exists():
        raise FileExistsError("Choose a fresh output directory")
    with archive_path.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    originals, aliases, parent = {}, {}, {}

    def root(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    with tempfile.TemporaryDirectory(dir=output) as temporary, ZipFile(archive_path) as archive:
        stage = Path(temporary)
        (stage / "images").mkdir()
        for info in sorted(archive.infolist(), key=lambda item: item.filename):
            path = PurePosixPath(info.filename)
            suffix = path.parts[-3:]
            if (len(suffix) != 3 or suffix[0] not in {"train", "val", "test"}
                    or suffix[1] not in {"NORMAL", "PNEUMONIA"}
                    or path.suffix.lower() not in {".jpg", ".jpeg"}
                    or path.name.startswith("._")):
                continue
            if info.file_size > 10 * 1024**2:
                raise ValueError("Archive contains an oversized image")
            data = archive.read(info)
            raw_hash = hashlib.sha256(data).hexdigest()
            if suffix in aliases:
                if aliases[suffix] != raw_hash:
                    raise ValueError("Conflicting archive aliases")
                continue
            aliases[suffix] = raw_hash
            image = decode(data)
            pixels = hashlib.sha256(image.tobytes()).hexdigest()
            group = group_name(path.name)
            parent.setdefault(group, group)
            label = int(suffix[1] == "PNEUMONIA")
            if pixels in originals:
                previous = originals[pixels]
                if previous["label"] != label:
                    raise ValueError("Duplicate image has conflicting labels")
                parent[root(group)] = root(previous["group"])
                continue
            originals[pixels] = dict(key=pixels, group=group, label=label)
            tensor, _ = letterbox(image)
            np.save(stage / "images" / f"{pixels}.npy", np.asarray(tensor)[..., None])

        rows = sorted(originals.values(), key=lambda row: row["key"])
        for row in rows:
            row["group"] = root(row["group"])
        folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
        for fold, (_, indices) in enumerate(folds.split(
                rows, [r["label"] for r in rows], [r["group"] for r in rows])):
            part = {0: "test", 1: "test", 2: "validation", 3: "calibration"}.get(fold, "train")
            for index in indices:
                rows[index]["partition"] = part
        seal = dict(seed=42, archive_sha256=archive_hash, partitions={},
                    grouping="Filename proxy and exact duplicates; patient identity unverified")
        for part in ("train", "validation", "calibration", "test"):
            selected = [row for row in rows if row["partition"] == part]
            if {row["label"] for row in selected} != {0, 1}:
                raise ValueError(f"{part} requires both classes")
            path = stage / f"{part}.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("key", "group", "label", "partition"))
                writer.writeheader()
                writer.writerows(selected)
            seal["partitions"][part] = dict(images=len(selected),
                positive=sum(row["label"] for row in selected),
                groups=len({row["group"] for row in selected}),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (stage / "seal.json").write_text(json.dumps(seal, indent=2), encoding="utf-8")
        for path in sorted(stage.iterdir(), key=lambda file: file.name == "seal.json"):
            path.rename(output / path.name)
    print(json.dumps(seal, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    prepare(args.archive, args.out)
