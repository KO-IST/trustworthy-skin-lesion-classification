import os
import cv2
import torch
import numpy as np
import pandas as pd

from captum.attr import IntegratedGradients
from models.models import create_model
from models.datasets import get_transforms
from pipeline.utils import read_config

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

CONFIG_PATH = "configs.json"
config = read_config(CONFIG_PATH)

IMAGE_DIR     = config["dataset"]["test_images"]
SAVE_DIR      = config["results"]["save_dir"]
STABILITY_DIR = os.path.join(SAVE_DIR, "stability_analysis")

NUM_CLASSES = 7
CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_size = config["dataset"]["input_size"]

# Integrated Gradients is used for Mamba
BACKBONE = "mambaout_small_rw"

# Normalize attribution map to [0, 1]
def normalize_map(x):
    x = x - x.min()
    x = x / (x.max() + 1e-8)
    return x

# Load model
def load_stability_csvs():
    # Load always_correct, always_wrong, unstable CSVs for the backbone
    paths = {
        "always_correct": f"{STABILITY_DIR}/{BACKBONE}_always_correct.csv",
        "always_wrong":   f"{STABILITY_DIR}/{BACKBONE}_always_wrong.csv",
        "unstable":       f"{STABILITY_DIR}/{BACKBONE}_unstable.csv",
    }

    data = {}
    for k, p in paths.items():
        data[k] = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

    return data


model_path = os.path.join(
    SAVE_DIR,
    f"best_model_{BACKBONE}_run0.pth"
)

if not os.path.exists(model_path):
    raise RuntimeError("Checkpoint not found for Mamba.")

print("Loading Mamba model...")
model = create_model(
    backbone=BACKBONE,
    num_classes=NUM_CLASSES,
    pretrained=False
)

model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

ig = IntegratedGradients(model)

_, val_transform = get_transforms(input_size)
stability_data = load_stability_csvs()

base_out_dir = os.path.join(SAVE_DIR, "mamba_xai_outputs_IG")
os.makedirs(base_out_dir, exist_ok=True)

for status, sdf in stability_data.items():

    if sdf.empty:
        continue

    print(f"[Mamba] Processing {status}: {len(sdf)} images")

    status_dir = os.path.join(base_out_dir, status)
    os.makedirs(status_dir, exist_ok=True)

    for _, row in sdf.iterrows():

        image_id = row["image"]
        true_label_idx = row["true_label"]

        image_path = os.path.join(IMAGE_DIR, image_id + ".jpg")
        if not os.path.exists(image_path):
            continue

        # Load and resize image
        image_bgr = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_resized = cv2.resize(image_rgb, (input_size, input_size))

        input_tensor = val_transform(image=image_resized)["image"]
        input_tensor = input_tensor.unsqueeze(0).to(device)

        # Get model prediction
        with torch.no_grad():
            outputs = model(input_tensor)
            pred_class = outputs.argmax(dim=1).item()

        if status in ["always_correct", "always_wrong"]:
            target_class = true_label_idx
        else:
            target_class = pred_class

        # Compute Integrated Gradients
        attributions = ig.attribute(
            input_tensor,
            target=target_class,
            n_steps=100   # higher steps = more stable IG
        )
        # Average across channels to get a single saliency map
        saliency = (
            attributions
            .mean(dim=1)
            .squeeze()
            .detach()
            .cpu()
            .numpy()
        )

        # Keep positive contributions
        saliency = np.maximum(saliency, 0)

        # Percentile clipping for stability
        low, high = np.percentile(saliency, (5, 99))
        saliency = np.clip(saliency, low, high)

        # Normalize
        saliency = normalize_map(saliency)

        # Slight smoothing
        saliency = cv2.GaussianBlur(saliency, (11, 11), 0)


        heatmap = cv2.applyColorMap(
            np.uint8(255 * saliency),
            cv2.COLORMAP_INFERNO
        )

        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(
            image_resized,
            0.6,
            heatmap,
            0.4,
            0
        )

        side_by_side = np.hstack([image_resized, overlay])

        true_label_name = CLASS_NAMES[true_label_idx]
        pred_label_name = CLASS_NAMES[pred_class]

        out_name = (
            f"{image_id}_true-{true_label_name}"
            f"_pred-{pred_label_name}.png"
        )

        cv2.imwrite(
            os.path.join(status_dir, out_name),
            cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR)
        )

        # Cleanup
        del attributions
        del input_tensor
        torch.cuda.empty_cache()


print("\nNormal Integrated Gradients visualizations generated successfully.")
