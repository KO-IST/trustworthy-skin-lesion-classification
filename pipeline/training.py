import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from models.datasets import HAMDataset, get_transforms, load_data
from models.models import create_model
from pipeline.utils import read_config, ensure_dir, EarlyStopping
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import os
import torch.nn as nn
from sklearn.metrics import f1_score, balanced_accuracy_score
import csv
import time
import matplotlib.pyplot as plt
from pipeline.utils import get_model_profile

def is_kan_training(config):
    return config["model"].get("use_kan", False)

def train(config_path="configs.json", save_path=None, backbone=None, run_id=None):

    config = read_config(config_path)
    use_kan = config["model"].get("use_kan", False)
    suffix = "-KAN" if use_kan else ""

    # base results dir
    ensure_dir(config['results']['save_dir'])

    # Logging directories
    ensure_dir(os.path.join(config['results']['save_dir'], "TrainLogs"))
    ensure_dir(os.path.join(config['results']['save_dir'], "TrainLogs", "Loss"))
    ensure_dir(os.path.join(config['results']['save_dir'], "TrainLogs", "Metrics"))

    if backbone is None:
        backbone = config['model']['backbone']

    if save_path is None:
        save_path = os.path.join(
            config['results']['save_dir'],
            f"best_model_{backbone}{suffix}.pth"
        )

    # saving results file per backbone 
    results_file = os.path.join(
        config['results']['save_dir'],
        f"TrainLogs/{backbone}{suffix}{run_id}_results.txt"
    )

    if not os.path.exists(results_file):
        with open(results_file, "w") as f:
            f.write("epoch,train_loss,val_loss,val_acc,macro_f1,balanced_acc,epoch_time_min,gpu_mem_gb\n")


    # load data
    train_df, val_df, _, class_names = load_data(
        config["dataset"]["train_csv"],
        config["dataset"]["val_csv"]
    )

    num_classes = len(class_names)

    profile = get_model_profile(backbone, config)

    input_size = profile["input_size"]
    batch_size = profile["batch_size"]
    learning_rate = profile["learning_rate"]

    print(f"[INFO] {backbone} → input={input_size}, batch={batch_size}, lr={learning_rate}")

    train_transform, val_transform = get_transforms(input_size)

    train_dataset = HAMDataset(
        train_df,
        config['dataset']['train_images'],
        transform=train_transform
    )

    val_dataset = HAMDataset(
        val_df,
        config['dataset']['val_images'],
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
        num_workers=config['training']['num_workers']
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config['training']['num_workers']
    )

    # model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_kan = is_kan_training(config)

    model = create_model(
        backbone,
        num_classes,
        pretrained=config['model']['pretrained'],
        use_kan=use_kan,
        config=config
    ).to(device)

    print(f"USE_KAN: {use_kan}")
    print(next(model.parameters()).device)

    print(next(model.parameters()).device)

    #  Loss & optimizer 
    class_weights = compute_class_weight(
        'balanced',
        classes=np.arange(num_classes),
        y=train_df['label']
    )
    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
        )

    lr = learning_rate

    # KAN models train more stably with smaller LR
    if use_kan:
        lr = lr * 0.5
        print(f"[INFO] KAN detected → reducing LR to {lr}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=2
    )


    early_stopper = EarlyStopping(
        patience=config["training"]["early_stop_patience"],
        min_delta=0.001
    )

    #  backbone-level time 
    backbone_start_time = time.time()

    #  Training loop 
    num_epochs = config['training']['num_epochs']
    for epoch in range(num_epochs):

        print(f"\nStarting Epoch {epoch+1}/{num_epochs}", flush=True)
        epoch_start_time = time.time()

        model.train()
        running_loss = 0.0

        for imgs, labels, _ in tqdm(
            train_loader,
            desc=f"{backbone} : Epoch {epoch+1}/{num_epochs}",
            unit="batch"
        ):
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            if use_kan:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f}"
        )

        #  Validation 
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for imgs, labels, _ in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)

                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = correct / total

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        val_macro_f1, val_bal_acc = evaluate_val_metrics(
            model,
            val_loader,
            device
        )

        print(
            f"Validation Macro-F1: {val_macro_f1:.4f} | "
            f"Balanced Acc: {val_bal_acc:.4f}"
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            gpu_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

        epoch_time = (time.time() - epoch_start_time) / 60

        #  log epoch 
        with open(results_file, "a") as f:
            f.write(
                f"{epoch+1},"
                f"{train_loss:.6f},"
                f"{val_loss:.6f},"
                f"{val_acc:.6f},"
                f"{val_macro_f1:.6f},"
                f"{val_bal_acc:.6f},"
                f"{epoch_time:.2f},"
                f"{gpu_mem:.2f}\n"
            )

        #  Early stopping 
        improved = early_stopper.step(-val_macro_f1)

        if improved:
            torch.save(model.state_dict(), save_path)

            print("Best model saved (based on Macro-F1)")

        if early_stopper.should_stop:
            print(f"Early stopping at epoch {epoch+1}")
            break
        scheduler.step(val_macro_f1)

    #  total backbone training time 
    total_time = time.time() - backbone_start_time

    with open(results_file, "a") as f:
        f.write("\n")
        f.write(f"TOTAL_TRAINING_TIME_SEC,{total_time:.2f}\n")

    plot_training_curves(
        results_file,
        config['results']['save_dir'],
        backbone,
        suffix,
        run_id
    )



def evaluate_val_metrics(model, val_loader, device):

    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels, _ in val_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    bal_acc = balanced_accuracy_score(all_labels, all_preds)

    return macro_f1, bal_acc


def plot_training_curves(results_file, save_dir, backbone, suffix="", run_id=""):
    epochs = []
    train_loss = []
    val_loss = []
    val_acc = []
    macro_f1 = []
    bal_acc = []

    with open(results_file, "r") as f:
        for line in f.readlines()[1:]:  # skip header
            line = line.strip()
            if not line:
                continue

            # skip total training time line
            if line.startswith("TOTAL"):
                continue

            parts = line.split(",")

            # skip malformed lines
            if len(parts) < 8:
                continue

            e, tl, vl, va, mf1, ba, _, _ = parts

            epochs.append(int(e))
            train_loss.append(float(tl))
            val_loss.append(float(vl))
            val_acc.append(float(va))
            macro_f1.append(float(mf1))
            bal_acc.append(float(ba))

    #  Loss plot 
    plt.figure()
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.plot(epochs, val_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title(backbone)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            save_dir,
            f"TrainLogs/Loss/{backbone}{suffix}{run_id}_loss.png"
        )
    )
    plt.close()

    # Metrics plot 
    plt.figure()
    plt.plot(epochs, val_acc, label="Val Acc")
    plt.plot(epochs, macro_f1, label="Macro F1")
    plt.plot(epochs, bal_acc, label="Balanced Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.legend()
    plt.title(backbone)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            save_dir,
            f"TrainLogs/Metrics/{backbone}{suffix}{run_id}_metrics.png"
        )
    )
    plt.close()
