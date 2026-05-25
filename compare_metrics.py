# compare_metrics.py
import json
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")  # headless-friendly backend
import matplotlib.pyplot as plt
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider
import numpy as np

# References file
references_path = "./dataset/UIC-captions.txt"

# Prediction files: (LoRA level, DoRA True/False, file path)
prediction_files = [
    ("LoRA8", False, "./test_predictions/predictions_LoRA8_DoRAFalse_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA16", False, "./test_predictions/predictions_LoRA16_DoRAFalse_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA32", False, "./test_predictions/predictions_LoRA32_DoRAFalse_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA64", False, "./test_predictions/predictions_LoRA64_DoRAFalse_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA8", True, "./test_predictions/predictions_LoRA8_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA16", True, "./test_predictions/predictions_LoRA16_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA32", True, "./test_predictions/predictions_LoRA32_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA64", True, "./test_predictions/predictions_LoRA64_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
]

# Load references
references = defaultdict(list)
with open(references_path, "r") as f:
    for line in f:
        key, caption = line.strip().split(" ", 1)
        img_name = key.split("#")[0]
        references[img_name].append(caption)

# Initialize scorers
bleu_scorer = Bleu(4)
rouge_scorer = Rouge()
cider_scorer = Cider()

# Store results
results = {}
for lora, dora, path in prediction_files:
    with open(path, "r") as f:
        predictions = json.load(f)
    common_keys = set(predictions.keys())
    refs_filtered = {k: references[k] for k in common_keys if k in references}
    hypotheses = {k: [predictions[k]] for k in common_keys if k in references}

    bleu_scores, _ = bleu_scorer.compute_score(refs_filtered, hypotheses)
    rouge_score, _ = rouge_scorer.compute_score(refs_filtered, hypotheses)
    cider_score, _ = cider_scorer.compute_score(refs_filtered, hypotheses)

    # Store all BLEU scores plus ROUGE-L and CIDEr
    results[(lora, dora)] = {
        "BLEU-1": bleu_scores[0],
        "BLEU-2": bleu_scores[1],
        "BLEU-3": bleu_scores[2],
        "BLEU-4": bleu_scores[3],
        "ROUGE-L": rouge_score,
        "CIDEr": cider_score,
    }

# Plotting: 2 rows x 3 columns for 6 metrics
metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr"]
lora_levels = ["LoRA8", "LoRA16", "LoRA32", "LoRA64"]
x = np.arange(len(lora_levels))
width = 0.35

fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for ax, metric in zip(axes, metrics):
    vals_false = [results[(lora, False)][metric] for lora in lora_levels]
    vals_true  = [results[(lora, True)][metric] for lora in lora_levels]

    ax.bar(x - width/2, vals_false, width, label="DoRA=False")
    ax.bar(x + width/2, vals_true, width, label="DoRA=True")

    ax.set_xticks(x)
    ax.set_xticklabels(lora_levels)
    ax.set_title(metric)
    ax.legend()

plt.suptitle("Metrics Comparison Across LoRA and DoRA Settings", fontsize=16)
plt.tight_layout()
plt.subplots_adjust(top=0.90)

# Save figure
plt.savefig("metrics_comparison.png")
print("Graph saved as metrics_comparison.png")
