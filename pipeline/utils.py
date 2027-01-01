import os
import json
import random
import numpy as np
import torch


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False

def read_config(path):
    with open(path, 'r') as f:
        config = json.load(f)
    return config

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


MODEL_PROFILES = {

    #  Transformer 
    "swin_tiny_patch4_window7_224": {
        "input_size": 224,
        "batch_size": 64,
        "learning_rate": 5e-5 
    },

    #  CNNs 
    "seresnext50_32x4d": {
        "input_size": 224,
        "batch_size": 64,
        "learning_rate": 2e-4 
    },

    "efficientnet_b5": {
        "input_size": 448,
        "batch_size": 16,    
        "learning_rate": 5e-5
    },

    "tf_efficientnetv2_s": {
        "input_size": 384,
        "batch_size": 32,    
        "learning_rate": 5e-5
    },

    "convnext_base": {
        "input_size": 224,
        "batch_size": 64,
        "learning_rate": 4e-5     
    },

    #  Mamba 
    "mambaout_small_rw": {
        "input_size": 224,
        "batch_size": 64,
        "learning_rate": 5e-5    
    },

    "maxvit_base_tf_224": {
        "input_size": 224,
        "batch_size": 32,
        "learning_rate": 4e-5    
    }
}



def get_model_profile(backbone, config):
    """
    Returns model-specific params with safe fallback to config defaults
    """
    profile = MODEL_PROFILES.get(backbone, {})

    return {
        "input_size": profile.get("input_size", config["dataset"]["input_size"]),
        "batch_size": profile.get("batch_size", config["training"]["batch_size"]),
        "learning_rate": profile.get("learning_rate", config["training"]["learning_rate"]),
    }
