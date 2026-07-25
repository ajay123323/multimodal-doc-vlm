try:
    import Levenshtein
    def get_levenshtein_distance(s1: str, s2: str) -> int:
        return Levenshtein.distance(s1, s2)
except ImportError:
    def get_levenshtein_distance(s1: str, s2: str) -> int:
        """Pure Python implementation of Levenshtein edit distance."""
        if len(s1) < len(s2):
            return get_levenshtein_distance(s2, s1)
        if len(s2) == 0:
            return len(s1)
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]

import numpy as np
from typing import List, Dict, Union, Tuple
from config import config

def compute_nls(prediction: str, ground_truth: str, threshold: float = 0.5) -> float:
    """
    Computes Normalized Levenshtein Similarity (NLS) between prediction and ground truth.
    """
    pred_clean = str(prediction).strip().lower()
    gt_clean = str(ground_truth).strip().lower()
    
    if len(pred_clean) == 0 and len(gt_clean) == 0:
        return 1.0
    if len(gt_clean) == 0:
        return 0.0
        
    edit_dist = get_levenshtein_distance(pred_clean, gt_clean)
    max_len = max(len(pred_clean), len(gt_clean))
    
    nls = 1.0 - (edit_dist / float(max_len))
    return nls if nls >= threshold else 0.0

def compute_anls(predictions: List[str], ground_truths: List[Union[str, List[str]]], threshold: float = 0.5) -> float:
    """
    Computes Average Normalized Levenshtein Similarity (ANLS) over a evaluation dataset.
    Supports multiple ground truths per question.
    """
    scores = []
    for pred, gt in zip(predictions, ground_truths):
        if isinstance(gt, list):
            # Take the max score among multiple acceptable ground truths
            max_score = max([compute_nls(pred, g, threshold) for g in gt]) if len(gt) > 0 else 0.0
            scores.append(max_score)
        else:
            scores.append(compute_nls(pred, gt, threshold))
            
    return float(np.mean(scores)) if len(scores) > 0 else 0.0

def compute_exact_match(predictions: List[str], ground_truths: List[str]) -> float:
    """Computes exact string match accuracy percentage."""
    matches = [
        1.0 if str(p).strip().lower() == str(g).strip().lower() else 0.0
        for p, g in zip(predictions, ground_truths)
    ]
    return float(np.mean(matches)) if len(matches) > 0 else 0.0

def evaluate_vlm_vs_ocr_baseline(
    vlm_predictions: List[str],
    ocr_predictions: List[str],
    ground_truths: List[str]
) -> Dict[str, float]:
    """
    Evaluates VLM performance against baseline OCR, computing ANLS and error reduction %.
    """
    vlm_anls = compute_anls(vlm_predictions, ground_truths, threshold=config.anls_threshold)
    ocr_anls = compute_anls(ocr_predictions, ground_truths, threshold=config.anls_threshold)
    
    vlm_em = compute_exact_match(vlm_predictions, ground_truths)
    ocr_em = compute_exact_match(ocr_predictions, ground_truths)
    
    vlm_error_rate = 1.0 - vlm_anls
    ocr_error_rate = 1.0 - ocr_anls
    
    # Error Reduction % = (Baseline_Error - VLM_Error) / Baseline_Error
    if ocr_error_rate > 0:
        error_reduction_pct = ((ocr_error_rate - vlm_error_rate) / ocr_error_rate) * 100.0
    else:
        error_reduction_pct = 0.0
        
    return {
        "vlm_anls": round(vlm_anls, 4),
        "ocr_baseline_anls": round(ocr_anls, 4),
        "vlm_exact_match": round(vlm_em * 100.0, 2),
        "ocr_exact_match": round(ocr_em * 100.0, 2),
        "vlm_error_rate": round(vlm_error_rate * 100.0, 2),
        "ocr_error_rate": round(ocr_error_rate * 100.0, 2),
        "error_reduction_percentage": round(error_reduction_pct, 2)
    }

if __name__ == "__main__":
    # Test ANLS edge cases
    gt = ["INV-2025-1001", "AcroCorp Solutions", "$1250.00"]
    vlm_preds = ["INV-2025-1001", "AcroCorp Solution", "$1250.00"]  # Minor typo in company name
    ocr_preds = ["1NV-2025-l001", "Acro Corp", "$1250"]             # Common OCR noise
    
    results = evaluate_vlm_vs_ocr_baseline(vlm_preds, ocr_preds, gt)
    print("[+] ANLS Metric Module Test:")
    for k, v in results.items():
        print(f"    - {k}: {v}")
