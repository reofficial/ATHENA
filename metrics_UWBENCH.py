import json
from collections import defaultdict
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice

predictions_path = "./test_predictions/UWBENCH_predictions_LoRA32_DoRAFalse_Qwen3.5VL2B_PreprocessingTrue.json"
eval_path = "./uwbench_raw/UWBench_EVAL_Caption.json"

# predictions: {filename: caption_string}
with open(predictions_path, "r") as f:
    predictions = json.load(f)

# ground truth from eval JSON
with open(eval_path, "r") as f:
    eval_data = json.load(f)

references = {item["image_id"]: [item["ground_truth"]] for item in eval_data}

common_keys = set(predictions.keys()) & set(references.keys())

if not common_keys:
    print("ERROR: No matching keys between predictions and references.")
    exit()

missing = set(predictions.keys()) - set(references.keys())
if missing:
    print(f"Warning: no references for {len(missing)} images: {missing}")

refs_filtered  = {k: references[k]   for k in common_keys}
hypotheses     = {k: [predictions[k]] for k in common_keys}

print(f"Evaluating {len(common_keys)} images")

# BLEU
bleu_scorer = Bleu(4)
bleu_scores, _ = bleu_scorer.compute_score(refs_filtered, hypotheses)
print("\nBLEU Scores")
for i, s in enumerate(bleu_scores, 1):
    print(f"  BLEU-{i}: {s:.4f}")

# ROUGE-L
rouge_scorer = Rouge()
rouge_score, _ = rouge_scorer.compute_score(refs_filtered, hypotheses)
print(f"\nROUGE-L: {rouge_score:.4f}")

# CIDEr
cider_scorer = Cider()
cider_score, _ = cider_scorer.compute_score(refs_filtered, hypotheses)
print(f"\nCIDEr: {cider_score:.4f}")

# SPICE
import os
import sys

try:
    spice_scorer = Spice()
    # Redirect at OS file descriptor level to suppress Java output
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    old_stdout_fd = os.dup(1)
    old_stderr_fd = os.dup(2)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)
    
    try:
        spice_score, _ = spice_scorer.compute_score(refs_filtered, hypotheses)
    finally:
        # Always restore, even if compute_score raises
        os.dup2(old_stdout_fd, 1)
        os.dup2(old_stderr_fd, 2)
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)
        os.close(devnull_fd)
    
    print(f"\nSPICE: {spice_score:.4f}")
except Exception as e:
    print(f"\nSPICE not available: {e}")
    
# pip install nltk
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
from nltk.translate.meteor_score import meteor_score as nltk_meteor
import numpy as np

meteor_scores = []
for k in common_keys:
    ref_tokens  = [r.split() for r in refs_filtered[k]]
    hyp_tokens  = hypotheses[k][0].split()
    meteor_scores.append(nltk_meteor(ref_tokens, hyp_tokens))

print(f"\nMETEOR: {np.mean(meteor_scores):.4f}")