import torch
import torch.nn as nn
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils import get_model_profile
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from models.datasets import HAMDataset, get_transforms
from models.models import create_model
from pipeline.utils import read_config

def is_kan_model(model_path):
    # Detect KAN variant from the filename suffix
    return model_path.endswith("-KAN.pth")

@torch.no_grad()
def extract_latent_features(model, loader, device):
    """
    Extract latent representations for a dataset.
    """
    model.eval()

    all_features = []
    all_labels = []
    all_image_ids = []

    for imgs, labels, image_ids in loader:
        imgs = imgs.to(device)

        # KAN models expose backbone separately; timm models use forward_features
        if hasattr(model, "backbone"):
            features = model.backbone(imgs)
        else:
            features = model.forward_features(imgs)

        # Flatten spatial dimensions for CNN / ConvNeXt outputs
        if features.ndim > 2:
            features = torch.flatten(features, start_dim=1)

        all_features.append(features.cpu())
        all_labels.extend(labels.numpy())
        all_image_ids.extend(image_ids)

    return (
        torch.cat(all_features).numpy(),
        np.array(all_labels),
        all_image_ids
    )

# Single model test
def test(
    model_path,
    config_path="configs.json",
    test_df=None,
    image_dir=None,
    metrics_name=None,
    backbone=None,
    run_id=0
):
    config = read_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if backbone is None:
        backbone = config["model"]["backbone"]
    if image_dir is None:
        image_dir = config["dataset"]["test_images"]
    if test_df is None:
        test_df = pd.read_csv(config["dataset"]["test_csv"])

    print("Backbone - " + backbone)

    # result directory
    base_result_dir = os.path.join(
        config["results"]["save_dir"],
        "single",
        backbone,
        "results"
    )
    os.makedirs(base_result_dir, exist_ok=True)

    # Infer class names from one-hot columns
    class_names = [
        c for c in test_df.columns
        if c not in ["image", "label"]
        and test_df[c].dropna().isin([0, 1]).all()
    ]
    num_classes = len(class_names)

    # Detect KAN from filename so the correct model architecture is loaded
    use_kan = is_kan_model(model_path)
    suffix = f"_run{run_id}"
    if use_kan:
        suffix += "-KAN"
    print(f"USE_KAN detected from filename: {use_kan}")

    model = create_model(
        backbone,
        num_classes,
        pretrained=config['model']['pretrained'],
        use_kan=use_kan,
        config=config
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Dataset
    profile = get_model_profile(backbone, config)
    test_transform = get_transforms(profile["input_size"])[1]
    test_dataset = HAMDataset(test_df, image_dir, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False
    )

    criterion = nn.CrossEntropyLoss()
    test_loss = 0.0

    all_preds, all_labels, all_probs = [], [], []
    per_image_results = []

    with torch.no_grad():
        for i, (imgs, labels, image_ids) in enumerate(test_loader, 1):
            print(f"Processed batch {i}/{len(test_loader)}")

            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)

            preds = torch.argmax(outputs, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            for img_id, pred, label in zip(image_ids, preds, labels):
                per_image_results.append({
                    "image": img_id,
                    "true_label": label.item(),
                    "pred_label": pred.item()
                })

            test_loss += criterion(outputs, labels).item()

    all_probs = np.array(all_probs)
    test_loss /= len(test_loader)

    # Save latent embeddings for PCA / t-SNE / UMAP analysis
    latent_features, latent_labels, latent_image_ids = extract_latent_features(
        model,
        test_loader,
        device
    )

    latent_dir = os.path.join(
        base_result_dir,
        "latent_space"
    )
    os.makedirs(latent_dir, exist_ok=True)

    np.save(
        os.path.join(latent_dir, f"{backbone}{suffix}_embeddings.npy"),
        latent_features
    )
    np.save(
        os.path.join(latent_dir, f"{backbone}{suffix}_labels.npy"),
        latent_labels
    )


    print(
        f"Latent space saved: {latent_features.shape} "
        f"for backbone {backbone}"
    )
    # Compute per-class accuracy from confusion matrix diagonal
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    per_class_accuracy = {
        cls: cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else np.nan
        for i, cls in enumerate(class_names)
    }

    report_dict = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        digits=2,
        output_dict=True
    )

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_preds,
            target_names=class_names,
            digits=2
        )
    )
    print(f"Test Loss: {test_loss:.4f}")

    # Determine metrics filename
    if metrics_name is None:
        metrics_name = f"test_metrics{suffix}.csv"

    # Append per-class accuracy and test loss to the report CSV
    df_report = pd.DataFrame(report_dict).transpose()
    df_report["per_class_accuracy"] = np.nan
    for cls, acc in per_class_accuracy.items():
        df_report.loc[cls, "per_class_accuracy"] = acc
    df_report.loc["test_loss", "f1-score"] = test_loss
    df_report.to_csv(os.path.join(base_result_dir, metrics_name))

    # Plots
    plot_confusion_matrix(
        all_labels, all_preds, class_names,
        os.path.join(base_result_dir, f"confusion_matrix{suffix}.png")
    )

    plot_per_class_accuracy(
        per_class_accuracy,
        os.path.join(base_result_dir, f"per_class_accuracy{suffix}.png")
    )

    save_metrics_table_png(
        report_dict, class_names,
        os.path.join(base_result_dir, f"metrics_table{suffix}.png")
    )

    plot_multiclass_roc(
        all_labels, all_probs, class_names,
        os.path.join(base_result_dir, f"roc{suffix}.png")
    )

    # Save per-image prediction CSV (used by stability_analysis.py)
    img_pred_dir = os.path.join(base_result_dir, "ImagePrediction")
    os.makedirs(img_pred_dir, exist_ok=True)
    pd.DataFrame(per_image_results).to_csv(
        os.path.join(img_pred_dir, f"multi_test_{backbone}_run{run_id}{suffix}.csv"),
        index=False
    )

    # Summary TXT
    log_dir = os.path.join(base_result_dir, "TestLog")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, f"{backbone}{suffix}_test_summary.txt"), "w") as f:
        f.write(f"Backbone: {backbone}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n\n")
        f.write("Per-class accuracy:\n")
        for cls, acc in per_class_accuracy.items():
            f.write(f"{cls}: {acc:.4f}\n")
        f.write("\n")
        f.write(classification_report(
            all_labels, all_preds,
            target_names=class_names, digits=4
        ))

    return {
        "loss": test_loss,
        "report": report_dict,
        "preds": all_preds,
        "labels": all_labels,
    }


# Ensemble test
def ensemble_test_multi_backbone(
    model_info,
    config_path="configs.json",
    test_df=None,
    image_dir=None,
    metrics_name="ensemble_multi_metrics.csv",
):
    config = read_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if image_dir is None:
        image_dir = config["dataset"]["test_images"]
    if test_df is None:
        test_df = pd.read_csv(config["dataset"]["test_csv"])

    # result directory
    base_result_dir = os.path.join(
        config["results"]["save_dir"],
        "ensemble",
        "results"
    )
    os.makedirs(base_result_dir, exist_ok=True)

    class_names = [
        c for c in test_df.columns
        if c not in ["image", "label"]
        and test_df[c].dropna().isin([0, 1]).all()
    ]
    num_classes = len(class_names)

    # Load all models in the ensemble
    models = []
    for model_path, backbone in model_info:

        use_kan = is_kan_model(model_path)
        print(f"Loading {backbone} | USE_KAN: {use_kan}")

        model = create_model(
            backbone,
            num_classes,
            pretrained=config['model']['pretrained'],
            use_kan=use_kan,
            config=config
        ).to(device)

        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        models.append(model)

    # Dataset
    test_transform = get_transforms(config["dataset"]["test_input_size"])[1]
    test_dataset = HAMDataset(test_df, image_dir, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False
    )

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels, _ in test_loader:
            imgs = imgs.to(device)
            # Average logits across all models before applying softmax
            logits_sum = sum(model(imgs) for model in models)
            avg_logits = logits_sum / len(models)

            probs = torch.softmax(avg_logits, dim=1)
            preds = torch.argmax(avg_logits, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)

    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        digits=2,
        output_dict=True
    )

    print("\nMULTI-BACKBONE ENSEMBLE REPORT:")
    print(
        classification_report(
            all_labels,
            all_preds,
            target_names=class_names,
            digits=2
        )
    )

    save_path = os.path.join(config["results"]["save_dir"], metrics_name)
    pd.DataFrame(report).transpose().to_csv(save_path)
    plot_confusion_matrix(
        all_labels, all_preds, class_names,
        os.path.join(base_result_dir, "ensemble_confusion_matrix.png")
    )

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    per_class_accuracy = {
        cls: cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else np.nan
        for i, cls in enumerate(class_names)
    }

    # Plot all visualisations
    plot_per_class_accuracy(
        per_class_accuracy,
        os.path.join(base_result_dir, "ensemble_per_class_accuracy.png")
    )

    plot_multiclass_roc(
        all_labels, all_probs, class_names,
        os.path.join(base_result_dir, "ensemble_roc.png")
    )

    save_metrics_table_png(
        report, class_names,
        os.path.join(base_result_dir, "ensemble_metrics_table.png")
    )

    log_dir = os.path.join(base_result_dir, "TestLog")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "ensemble_test_summary.txt"), "w") as f:
        f.write("ENSEMBLE MODEL RESULTS\n\n")
        f.write(classification_report(
            all_labels, all_preds,
            target_names=class_names, digits=4
        ))
        f.write("\n\nPer-class accuracy:\n")
        for cls, acc in per_class_accuracy.items():
            f.write(f"{cls}: {acc:.4f}\n")

    return report

# confusion matrix
def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# per class accuracy bar chart
def plot_per_class_accuracy(per_class_accuracy, save_path):
    plt.figure(figsize=(10, 4))
    plt.bar(
        per_class_accuracy.keys(),
        per_class_accuracy.values()
    )
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_metrics_table_png(report_dict, class_names, save_path):
    # Build precision / recall / F1 table and save as PNG
    data = {
        cls: [
            report_dict[cls]["precision"],
            report_dict[cls]["recall"],
            report_dict[cls]["f1-score"]
        ]
        for cls in class_names
    }

    df = pd.DataFrame(
        data,
        index=["Precision", "Recall", "F1-score"]
    )
    df["Mean"] = df.mean(axis=1)

    plt.figure(figsize=(12, 4))
    plt.axis("off")

    table = plt.table(
        cellText=np.round(df.values, 3),
        colLabels=df.columns,
        rowLabels=df.index,
        loc="center"
    )
    table.scale(1, 1.6)

    plt.title("Category Metrics")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# one-vs-rest ROC curve per class
def plot_multiclass_roc(y_true, y_probs, class_names, save_path):
    plt.figure(figsize=(7, 6))

    y_true_bin = np.eye(len(class_names))[y_true]

    for i, cls in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()