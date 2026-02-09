import warnings
import os
import time

# Suppress all warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import random
import sys

# Suppress torch warnings
torch.set_warn_always(False)

from networks.lm_to_vlm import LM_2_VLM, device
from datasets.lm_dataloader import LMDataset, get_dataset
from transformers import AutoTokenizer
import subprocess
from rich.console import Console
from rich.panel import Panel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def main():
    print(f"Using device: {device}")
    # 1. Setup Model and Tokenizer
    # model_name = "Qwen/Qwen3-0.6B"
    # ckpt_path = "models/vlm_qwen_peft/latest"

    model_name = "HuggingFaceTB/SmolLM-135M-Instruct"
    ckpt_path = "models/vlm_peft/latest"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    model = LM_2_VLM(model_name=model_name, pad_token_id=tokenizer.pad_token_id)
    dataset, _ = get_dataset(tokenizer_name=model_name)
    # Check for checkpoint
    model.load_checkpoint(ckpt_path)
    model.to(device)
    model.eval()

    
