import pandas as pd
import glob
import os
import re
import shutil


RESULTS_DIR = "results/result_folder/single" # Per-backbone result folders
OUT_DIR = "results/result_folder/stability_analysis" # path to stability analysis folder
IMAGE_DIR = "data/ISIC2018_Task3_Test_Input" # Test images folder 
IMAGE_EXT = ".jpg"

os.makedirs(OUT_DIR, exist_ok=True)
# ISIC 2018 Task 3 class names
CLASS_NAMES = [
    "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"
]

label_to_name = {i: name for i, name in enumerate(CLASS_NAMES)}

# Load all per-image prediction CSVs across all backbones & runs
# Expected filename format: multi_test_<backbone>_run<N>.csv
csv_files = glob.glob(
    os.path.join(
        RESULTS_DIR,
        "**/results/ImagePrediction/multi_test_*_run*.csv"
    ),
    recursive=True
)

if len(csv_files) == 0:
    raise RuntimeError("No multi_test_*_run*.csv files found")

records = []

for csv_path in csv_files:
    fname = os.path.basename(csv_path)

    match = re.match(r"multi_test_(.+)_run(\d+)\.csv", fname)
    if not match:
        continue

    backbone = match.group(1)
    run_id = int(match.group(2))

    df = pd.read_csv(csv_path)

    required_cols = {"image", "true_label", "pred_label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Missing columns in {fname}")

    df["correct"] = (df["true_label"] == df["pred_label"]).astype(int)
    df["backbone"] = backbone
    df["run"] = run_id

    records.append(df)

# Combine all runs and backbones into a single DataFrame
all_df = pd.concat(records, ignore_index=True)

print(f"Loaded {len(csv_files)} CSV files")
print(f"Total predictions: {len(all_df)}")

# copy images into organised folders by stability status
def save_images_by_status(df, backbone, status_name):
    """
    df must contain: image, true_label, pred_label
    """
    for _, row in df.iterrows():
        img_id = row["image"]
        true_cls = label_to_name[row["true_label"]]
        pred_cls = label_to_name[row["pred_label"]]

        src_img = os.path.join(IMAGE_DIR, img_id + IMAGE_EXT)
        if not os.path.exists(src_img):
            continue

        if status_name == "correct":
            dst_dir = os.path.join(
                OUT_DIR,
                "images",
                backbone,
                true_cls,
                "correct"
            )
        else:
            dst_dir = os.path.join(
                OUT_DIR,
                "images",
                backbone,
                true_cls,
                "incorrect",
                pred_cls
            )

        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src_img, dst_dir)

# Per-backbone stability analysis
# An image is:
#   always_correct — correct in every run
#   always_wrong   — wrong in every run
#   unstable       — sometimes correct, sometimes wrong
per_class_all_backbones = []

for backbone, bdf in all_df.groupby("backbone"):
    print(f"\nAnalyzing backbone: {backbone}")

    n_runs = bdf["run"].nunique()

    # Count how many runs each image was predicted correctly
    summary = (
        bdf.groupby("image")
           .agg(
               correct_count=("correct", "sum"),
               true_label=("true_label", "first")
           )
           .reset_index()
    )

    always_correct = summary[summary.correct_count == n_runs]
    always_wrong = summary[summary.correct_count == 0]
    unstable = summary[
        (summary.correct_count > 0) &
        (summary.correct_count < n_runs)
    ]

    # Save per-backbone stability CSVs
    always_correct.to_csv(
        f"{OUT_DIR}/{backbone}_always_correct.csv",
        index=False
    )
    always_wrong.to_csv(
        f"{OUT_DIR}/{backbone}_always_wrong.csv",
        index=False
    )
    unstable.to_csv(
        f"{OUT_DIR}/{backbone}_unstable.csv",
        index=False
    )

    print(
        f"{backbone}: "
        f"{len(always_correct)} always correct | "
        f"{len(always_wrong)} always wrong | "
        f"{len(unstable)} unstable"
    )

    # Recover prediction info
    ac_full = bdf[bdf["image"].isin(always_correct["image"])].drop_duplicates("image")
    aw_full = bdf[bdf["image"].isin(always_wrong["image"])].drop_duplicates("image")

    # Save images
    save_images_by_status(ac_full, backbone, status_name="correct")
    save_images_by_status(aw_full, backbone, status_name="incorrect")

    for cls_idx in sorted(summary["true_label"].unique()):
        cls_name = label_to_name.get(cls_idx, str(cls_idx))

        ac = always_correct[always_correct["true_label"] == cls_idx].shape[0]
        aw = always_wrong[always_wrong["true_label"] == cls_idx].shape[0]
        un = unstable[unstable["true_label"] == cls_idx].shape[0]

        per_class_all_backbones.append({
            "backbone": backbone,
            "class": cls_name,
            "always_correct": ac,
            "always_wrong": aw,
            "unstable": un,
            "total_images": ac + aw + un
        })

per_class_df = pd.DataFrame(per_class_all_backbones)

per_class_df.to_csv(
    f"{OUT_DIR}/per_class_stability_all_backbones.csv",
    index=False
)

print("\nSaved per-class stability summary:")
print(per_class_df)

# An image is always_correct only if correct in every run of every backbone
total_runs = all_df[["backbone", "run"]].drop_duplicates().shape[0]

global_summary = (
    all_df.groupby("image")
          .agg(
              correct_count=("correct", "sum"),
              true_label=("true_label", "first")
          )
          .reset_index()
)

def classify_global(row):
    if row.correct_count == total_runs:
        return "always_correct"
    elif row.correct_count == 0:
        return "always_wrong"
    else:
        return "unstable"

global_summary["status"] = global_summary.apply(classify_global, axis=1)
global_summary["class"] = global_summary["true_label"].map(label_to_name)

global_summary.to_csv(
    f"{OUT_DIR}/global_stability_summary.csv",
    index=False
)

print("\nGlobal stability summary saved")
print("\nImage folders saved under:")
print(f"{OUT_DIR}/images/")
