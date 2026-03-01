"""
Training loop with validation, early stopping, LR scheduling, and checkpointing.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import (
    LEARNING_RATE, WEIGHT_DECAY, EPOCHS, PATIENCE,
    GRAD_CLIP_NORM, SCHEDULER_FACTOR, SCHEDULER_PATIENCE,
    BEST_MODEL_PATH, RESUME_CHECKPOINT_PATH,
)


def train(model, train_loader, val_loader, device):
    """Run the full training loop.

    Parameters
    ----------
    model : nn.Module
    train_loader, val_loader : DataLoader
    device : torch.device

    Returns
    -------
    history : dict  with keys ``train_loss`` and ``val_acc``
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # ── Resume from checkpoint ──────────────────────
    start_epoch = 0
    best_acc = 0.0
    best_val_loss = float("inf")

    if os.path.exists(RESUME_CHECKPOINT_PATH):
        ckpt = torch.load(RESUME_CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"]
        best_acc = ckpt.get("best_acc", 0.0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed from epoch {start_epoch}")

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE
    )

    es_counter = 0
    history = {"train_loss": [], "val_acc": []}

    for epoch in range(start_epoch, EPOCHS):
        # ── Training phase ──────────────────────────
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", unit="batch")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (preds == labels).sum().item()

            loop.set_postfix(
                loss=running_loss / (loop.n + 1),
                acc=f"{100 * train_correct / train_total:.2f}%",
            )

        avg_train_loss = running_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total

        # ── Validation phase ────────────────────────
        avg_val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(avg_train_loss)
        history["val_acc"].append(val_acc)

        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val   Loss: {avg_val_loss:.4f} | Val   Acc: {val_acc:.2f}%")

        # ── Scheduler ───────────────────────────────
        scheduler.step(avg_val_loss)

        # ── Early stopping ──────────────────────────
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            es_counter = 0
        else:
            es_counter += 1
            print(f"  EarlyStopping counter: {es_counter}/{PATIENCE}")
            if es_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

        # ── Save best model ─────────────────────────
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  Best model saved ({val_acc:.2f}%)")

        # ── Checkpoint ──────────────────────────────
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_acc": best_acc,
                "best_val_loss": best_val_loss,
            },
            RESUME_CHECKPOINT_PATH,
        )
        print("-" * 40)

    return history


def evaluate(model, loader, criterion, device):
    """Run one validation / test pass.

    Returns
    -------
    avg_loss : float
    accuracy : float  (percentage)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

    avg_loss = total_loss / len(loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy
