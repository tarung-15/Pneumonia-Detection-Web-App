"""Select a trained DenseNet121 checkpoint on validation average precision."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import CLASSES, ROOT, Cohort
from .model import build_model, training_mode


def evaluate(model, loader, criterion, device, forward=None):
    model.eval()
    forward = model if forward is None else forward
    labels, scores, total_loss = [], [], 0.
    with torch.inference_mode():
        for images, target in loader:
            logits = forward(images.to(device))
            total_loss += float(criterion(logits, target.to(device))) * len(target)
            scores.extend(logits.softmax(1)[:, 1].cpu().tolist())
            labels.extend(target.tolist())
    predictions = np.asarray(scores) > .5
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(labels, predictions)),
                precision=float(precision_score(labels, predictions, zero_division=0)),
                recall=float(recall_score(labels, predictions, zero_division=0)),
                f1=float(f1_score(labels, predictions, zero_division=0)),
                roc_auc=float(roc_auc_score(labels, scores)), average_precision=float(average_precision_score(labels, scores)),
                specificity=float(tn/(tn+fp)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                loss=total_loss/len(labels))


def cache_features(stem, loader, device, name):
    """Cache one deterministic transformed view per exam after the split."""
    features, labels = [], []
    stem.eval()
    with torch.no_grad():
        for step, (images, target) in enumerate(loader, start=1):
            features.append(stem(images.to(device)).cpu())
            labels.append(target)
            if step % 100 == 0:
                print(f"Cached {name} batch {step}/{len(loader)}", flush=True)
    return TensorDataset(torch.cat(features), torch.cat(labels))


def run(args):
    if args.epochs < 1 or args.batch < 2:
        raise ValueError("Use at least one epoch and a batch size of at least two")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = Cohort(args.data, "train", augment=True, flip=args.flip)
    validation = Cohort(args.data, "validation")
    if train.groups & validation.groups or train.keys & validation.keys:
        raise ValueError("Development partitions overlap")
    load = lambda data, shuffle=False: DataLoader(data, batch_size=args.batch, shuffle=shuffle)
    train_loader, val_loader = load(train, True), load(validation)
    model = build_model(pretrained=True).to(device)
    forward = model
    if args.cache_frozen:
        stem = nn.Sequential(*list(model.features.children())[:-2])
        train_loader = load(cache_features(stem, load(train), device, "train"), True)
        val_loader = load(cache_features(stem, val_loader, device, "validation"))

        def forward(features):
            features = model.features.norm5(model.features.denseblock4(features)).relu()
            return model.classifier(features.mean(dim=(2, 3)))

    weights = len(train)/(2*np.bincount(train.labels, minlength=2))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    best, best_state, history = -1., None, []
    print(f"Training on {device} with {len(train)} images", flush=True)
    for epoch in range(1, args.epochs+1):
        training_mode(model)
        loss_sum = 0.
        for step, (images, labels) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(forward(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()*len(labels)
            if step % 100 == 0:
                print(f"Epoch {epoch}: {step}/{len(train_loader)} batches", flush=True)
        metrics = evaluate(model, val_loader, criterion, device, forward)
        history.append(dict(epoch=epoch, training_loss=loss_sum/len(train), validation=metrics))
        print(json.dumps(history[-1]), flush=True)
        if metrics["average_precision"] > best:
            best = metrics["average_precision"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    test = Cohort(args.data, "test")
    if test.groups & (train.groups | validation.groups) or test.keys & (train.keys | validation.keys):
        raise ValueError("Test partition overlaps development")
    model.load_state_dict(best_state)
    results = evaluate(model, load(test), criterion, device)
    report = dict(seed=42, class_names=list(CLASSES), selected_epoch=best_epoch,
                  training_images=len(train), validation_images=len(validation), test_images=len(test),
                  filename_groups=len(test.groups), flip_enabled=args.flip,
                  cache_frozen=args.cache_frozen,
                  cohort_seal_sha256=hashlib.sha256((args.data/"seal.json").read_bytes()).hexdigest(),
                  history=history, test=results)
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".pth.tmp")
    torch.save(dict(state_dict=best_state, classes=list(CLASSES), report=report), staged)
    staged.replace(path)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--output", type=Path, default=ROOT/"models/densenet121_pneumonia.pth")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--cache-frozen", action="store_true",
                        help="Cache one augmented training view through the frozen stem")
    parser.add_argument("--flip", action="store_true",
                        help="Enable training-only horizontal flips for a separate experiment")
    run(parser.parse_args())
