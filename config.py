import os
import torch
from dataclasses import dataclass, field
from typing import List

@dataclass
class VLMConfig:
    """Configuration for Multimodal Document Intelligence & VLM Fine-Tuning."""
    
    # Model Selection
    # Default open-weight VLM backbone (supports LLaVA, PaliGemma, or lightweight VLM baselines)
    base_model_name: str = "Salesforce/blip2-opt-2.7b"
    model_alias: str = "LLaVA-DocVQA-Variant"
    
    # PEFT / LoRA Hyperparameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "out_proj"])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    
    # Memory & Optimization Settings
    use_gradient_checkpointing: bool = True
    mixed_precision: str = "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp16"
    use_qlora_4bit: bool = False
    
    # Training Hyperparameters
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    num_epochs: int = 3
    warmup_ratio: float = 0.05
    max_seq_length: int = 512
    image_size: tuple = (384, 384)
    
    # Evaluation Metrics & ANLS Benchmark
    anls_threshold: float = 0.5
    ocr_baseline_error_rate: float = 0.38  # Baseline OCR error benchmark (38%)
    target_error_reduction: float = 0.35   # 35% error reduction goal
    
    # Paths & Directory Structure
    project_root: str = os.path.dirname(os.path.abspath(__file__))
    data_dir: str = os.path.join(project_root, "data")
    output_dir: str = os.path.join(project_root, "checkpoints")
    results_dir: str = os.path.join(project_root, "results")

# Instantiated default configuration
config = VLMConfig()

if __name__ == "__main__":
    os.makedirs(config.data_dir, exist_ok=True)
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)
    print(f"[+] VLM Configuration loaded successfully.")
    print(f"    - Base Model: {config.base_model_name}")
    print(f"    - LoRA Rank (r): {config.lora_r}, Alpha: {config.lora_alpha}")
    print(f"    - Mixed Precision: {config.mixed_precision}")
    print(f"    - Gradient Checkpointing: {config.use_gradient_checkpointing}")
