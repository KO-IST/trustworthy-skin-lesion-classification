import subprocess
import os
import pandas as pd
import shutil

from pipeline.training import train
from pipeline.testing import test
from models.datasets import load_data, plot_class_distribution
from pipeline.utils import read_config, ensure_dir, set_seed
from pipeline.testing import ensemble_test_multi_backbone
import time



if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    start_time = time.perf_counter()
    config_path = "configs.json"
    # read config file
    config = read_config(config_path)

    NUM_RUNS = config["experiment"]["num_runs"]

    results_dir = config["results"]["save_dir"]

    os.makedirs(results_dir, exist_ok=True)

    shutil.copy(
        config_path,
        os.path.join(results_dir, "config.json")
    )

    # load train/test/val
    train_df, val_df, test_df, class_names = load_data(
        config["dataset"]["train_csv"],
        config["dataset"]["val_csv"],
        config["dataset"]["test_csv"]
    )

    class_columns = [c for c in test_df.columns if c != "image"]
    test_df["label"] = test_df[class_columns].values.argmax(axis=1)

    # Run experiments
    backbones = [
        config["model"]["backbone_1"],     
        config["model"]["backbone_2"], 
        config["model"]["backbone_3"],
        config["model"]["backbone_4"],
        config["model"]["backbone_5"],
        config["model"]["backbone_6"],
        config["model"]["backbone_7"]
    ]

    all_results = []

    for backbone in backbones:
        print(f" Running experiments for {backbone}")
        config["model"]["backbone"] = backbone

        for run in range(NUM_RUNS):

            print(f"\n--- {backbone} | Run {run + 1}/{NUM_RUNS} ---")

            # Set seed before training
            set_seed(run)

            use_kan = config["model"].get("use_kan", False)
            suffix = "-KAN" if use_kan else ""

            filename = f"best_model_{backbone}_run{run}{suffix}.pth"

            model_path = os.path.join(
                config["results"]["save_dir"],
                filename
            )


            # Train
            if not os.path.exists(model_path):
                train(config_path, save_path=model_path, backbone=backbone, run_id=run)
            else:
                print(f"Model already exists: {model_path} skipping training")

            # Evaluate on test set
            internal = test(
                model_path,
                config_path=config_path,
                test_df=test_df,
                metrics_name=f"test_data_metrix_{backbone}_run{run}{suffix}.csv",
                backbone=backbone,
                run_id=run
            )

            all_results.append({
                "backbone": backbone,
                "run": run,
                "accuracy": internal["report"]["accuracy"],
                "macro_f1": internal["report"]["macro avg"]["f1-score"],
                "loss": internal["loss"],
            })
        # Path to models for ensemble
        model_info = [
        (f"path_to_saved_model_1", "backbone_1"),
        (f"path_to_saved_model_2", "backbone_2"),
        (f"path_to_saved_model_3", "backbone_3"),
        (f"path_to_saved_model_4", "backbone_4"),
        ]
        

        print("Models selected for ensemble:")
        for path, backbone in model_info:
            print(f"{backbone} → {path}")

        # Ensemble models
        ensemble_test_multi_backbone(
            model_info=model_info,
            config_path=config_path,
            test_df=test_df,
            metrics_name="ensemble_model_run{run}{suffix}.csv"
        )

    # Save all run results
    results_df = pd.DataFrame(all_results)
    results_csv = os.path.join(
        config["results"]["save_dir"],
        "all_runs_results.csv"
    )
    results_df.to_csv(results_csv, index=False)

    print("\n=== All experiments completed ===")
    print(f"Results saved to: {results_csv}")

    end_time = time.perf_counter()
    elapsed = end_time - start_time

    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)

    print("\nTotal execution time:")
    print(f"{hours}h {minutes}m {seconds}s")
