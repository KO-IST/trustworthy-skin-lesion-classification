import os
import cv2
import torch
import numpy as np
import pandas as pd

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from models.models import create_model
from models.atasets import get_transforms
from pipeline.utils import read_config, get_model_profile


# Load config and set up paths
CONFIG_PATH = "configs.json"
config = read_config(CONFIG_PATH)

IMAGE_DIR     = config["dataset"]["test_images"]
SAVE_DIR      = config["results"]["save_dir"]
STABILITY_DIR = os.path.join(SAVE_DIR, "stability_analysis")

NUM_CLASSES = 7
CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Collect all backbone names from config
backbones = [v for k, v in config["model"].items() if k.startswith("backbone")]
print("Backbones to process:", backbones)


def normalize_cam(cam):
    # Normalize CAM values to [0, 1]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam


def load_stability_csvs(backbone):
    # Load always_correct, always_wrong, unstable CSVs for a given backbone
    paths = {
        "always_correct": f"{STABILITY_DIR}/{backbone}_always_correct.csv",
        "always_wrong":   f"{STABILITY_DIR}/{backbone}_always_wrong.csv",
        "unstable":       f"{STABILITY_DIR}/{backbone}_unstable.csv",
    }
    data = {}
    for k, p in paths.items():
        data[k] = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    return data


def custom_swin_reshape_transform(tensor):
    # Swin outputs 
    if len(tensor.shape) == 4:
        return tensor.permute(0, 3, 1, 2)
    elif len(tensor.shape) == 3:
        B, L, C = tensor.shape
        h = w = int(L ** 0.5)
        tensor = tensor.reshape(B, h, w, C)
        return tensor.permute(0, 3, 1, 2)
    else:
        raise ValueError(f"Unexpected tensor shape: {tensor.shape}")


# Stores CAM maps per image across backbones for ensemble averaging
ensemble_store = {"always_correct": {}, "always_wrong": {}, "unstable": {}}


for backbone in backbones:
    print(f"\n========== Grad-CAM for {backbone} ==========")

    profile = get_model_profile(backbone, config)
    input_size = profile["input_size"]

    # Use validation transform
    _, val_transform = get_transforms(input_size)

    model_path = os.path.join(SAVE_DIR, "models", f"best_model_{backbone}_run0.pth")

    if not os.path.exists(model_path):
        print(f"Skipping {backbone} — checkpoint not found")
        continue

    stability_data = load_stability_csvs(backbone)
    if all(df.empty for df in stability_data.values()):
        print(f"Skipping {backbone} — no stability CSVs found")
        continue

    # Create output directories per stability status
    base_out_dir = os.path.join(SAVE_DIR, "gradcam_outputs", backbone)
    status_dirs = {k: os.path.join(base_out_dir, k) for k in stability_data.keys()}
    for d in status_dirs.values():
        os.makedirs(d, exist_ok=True)

    # Load model weights
    model = create_model(backbone=backbone, num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Select the target layer for Grad-CAM based on architecture
    reshape_transform = None
    if backbone.startswith("convnext"):
        target_layers = [model.stages[-1].blocks[-1].conv_dw]
    elif "efficientnet" in backbone or "tf_efficientnet" in backbone:
        target_layers = [model.blocks[-1]]
    elif backbone.startswith("swin"):
        # Swin needs a reshape transform to convert sequence output to spatial
        target_layers = [model.layers[-1].blocks[-1].attn]
        reshape_transform = custom_swin_reshape_transform
    elif backbone.startswith("maxvit"):
        target_layers = [model.stages[-1]]
    elif hasattr(model, "layer4"):
        # ResNet-style backbones
        target_layers = [model.layer4[-1]]
    else:
        raise RuntimeError(f"Cannot infer target layer for {backbone}")

    cam = GradCAM(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_transform
    )

    for status, sdf in stability_data.items():
        if sdf.empty:
            continue

        print(f"[{backbone}] Processing {status}: {len(sdf)} images")

        for _, row in sdf.iterrows():
            image_id       = row["image"]
            true_label_idx = row["true_label"]
            true_label_name = CLASS_NAMES[true_label_idx]

            image_path = os.path.join(IMAGE_DIR, image_id + ".jpg")
            if not os.path.exists(image_path):
                continue

            # Load and resize image — resize first so CAM and image are aligned
            image_bgr     = cv2.imread(image_path)
            image_rgb     = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_resized = cv2.resize(image_rgb, (input_size, input_size))
            image_float   = image_resized.astype(np.float32) / 255.0

            # Apply normalization transform on the resized image
            input_tensor = val_transform(image=image_resized)["image"]
            input_tensor = input_tensor.unsqueeze(0).to(device)

            # Get model prediction
            with torch.no_grad():
                outputs    = model(input_tensor)
                pred_class = outputs.argmax(dim=1).item()

            pred_label_name = CLASS_NAMES[pred_class]

            # Use true label as target for correct/wrong images, predicted label for unstable
            target_class = true_label_idx if status in ["always_correct", "always_wrong"] else pred_class
            targets = [ClassifierOutputTarget(target_class)]

            # Generate and normalize the CAM
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
            grayscale_cam = normalize_cam(grayscale_cam)

            # Accumulate CAMs per image for optional ensemble averaging
            ensemble_store.setdefault(status, {}).setdefault(image_id, []).append(grayscale_cam)

            cam_image    = show_cam_on_image(image_float, grayscale_cam, use_rgb=True)
            side_by_side = np.hstack([image_resized, cam_image])
            out_name     = f"{image_id}_true-{true_label_name}_pred-{pred_label_name}.png"

            cv2.imwrite(
                os.path.join(status_dirs[status], out_name),
                cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR)
            )

    print(f"Finished Grad-CAM for {backbone}")