# compare_metrics_hf.py
import json
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider
import numpy as np

# References
references_path = "./dataset/UIC-captions.txt"

# Prediction files
prediction_files = [
    ("LoRA8", False, "BLIP-2", "./test_predictions/predictions_LoRA8_DoRAFalse_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA16", False, "BLIP-2", "./test_predictions/predictions_LoRA16_DoRAFalse_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA32", False, "BLIP-2", "./test_predictions/predictions_LoRA32_DoRAFalse_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA64", False, "BLIP-2", "./test_predictions/predictions_LoRA64_DoRAFalse_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA8", True, "BLIP-2", "./test_predictions/predictions_LoRA8_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA16", True, "BLIP-2", "./test_predictions/predictions_LoRA16_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA32", True, "BLIP-2", "./test_predictions/predictions_LoRA32_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA64", True, "BLIP-2", "./test_predictions/predictions_LoRA64_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
    # ("LoRA128", True, "BLIP-2", "./test_predictions/predictions_LoRA64_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"),
    ("LoRA8", False, "SmolVLM", "./test_predictions/predictions_LoRA8_DoRAFalse_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA16", False, "SmolVLM", "./test_predictions/predictions_LoRA16_DoRAFalse_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA32", False, "SmolVLM", "./test_predictions/predictions_LoRA32_DoRAFalse_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA64", False, "SmolVLM", "./test_predictions/predictions_LoRA64_DoRAFalse_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA8", True, "SmolVLM", "./test_predictions/predictions_LoRA8_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA16", True, "SmolVLM", "./test_predictions/predictions_LoRA16_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA32", True, "SmolVLM", "./test_predictions/predictions_LoRA32_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA64", True, "SmolVLM", "./test_predictions/predictions_LoRA64_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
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
for lora, dora, model, path in prediction_files:
    try:
        with open(path, "r") as f:
            predictions = json.load(f)
    except FileNotFoundError:
        print(f"Warning: {path} not found, skipping.")
        continue

    common_keys = set(predictions.keys())
    refs_filtered = {k: references[k] for k in common_keys if k in references}
    hypotheses = {k: [predictions[k]] for k in common_keys if k in references}

    bleu_scores, _ = bleu_scorer.compute_score(refs_filtered, hypotheses)
    rouge_score, _ = rouge_scorer.compute_score(refs_filtered, hypotheses)
    cider_score, _ = cider_scorer.compute_score(refs_filtered, hypotheses)

    results[(lora, dora, model)] = {
        "BLEU-1": bleu_scores[0],
        "BLEU-2": bleu_scores[1],
        "BLEU-3": bleu_scores[2],
        "BLEU-4": bleu_scores[3],
        "ROUGE-L": rouge_score,
        "CIDEr": cider_score,
    }

# Plotting

lora_levels = ["LoRA8", "LoRA16", "LoRA32", "LoRA64"]
x = np.arange(len(lora_levels))
width = 0.2

bar_order = [
    ("BLIP-2", False),
    ("BLIP-2", True),
    ("SmolVLM", False),
    ("SmolVLM", True),
]

# --- BLEU (1–4) ---
bleu_metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for ax, metric in zip(axes, bleu_metrics):
    for j, (model, dora) in enumerate(bar_order):
        vals = [results.get((lora, dora, model), {metric: 0})[metric]
                for lora in lora_levels]
        shift = (j - 1.5) * width
        ax.bar(x + shift, vals, width, label=f"{model} DoRA={dora}")

    ax.set_xticks(x)
    ax.set_xticklabels(lora_levels)
    ax.set_title(metric)
    ax.legend(fontsize=8)

plt.suptitle("BLEU Scores Comparison", fontsize=14)
plt.tight_layout()
plt.subplots_adjust(top=0.90)
plt.savefig("bleu_comparison.png")
plt.close()

# --- ROUGE ---
fig, ax = plt.subplots(figsize=(10, 6))
metric = "ROUGE-L"

for j, (model, dora) in enumerate(bar_order):
    vals = [results.get((lora, dora, model), {metric: 0})[metric]
            for lora in lora_levels]
    shift = (j - 1.5) * width
    ax.bar(x + shift, vals, width, label=f"{model} DoRA={dora}")

ax.set_xticks(x)
ax.set_xticklabels(lora_levels)
ax.set_title("ROUGE-L")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("rouge_comparison.png")
plt.close()

# --- CIDEr ---
fig, ax = plt.subplots(figsize=(10, 6))
metric = "CIDEr"

for j, (model, dora) in enumerate(bar_order):
    vals = [results.get((lora, dora, model), {metric: 0})[metric]
            for lora in lora_levels]
    shift = (j - 1.5) * width
    ax.bar(x + shift, vals, width, label=f"{model} DoRA={dora}")

ax.set_xticks(x)
ax.set_xticklabels(lora_levels)
ax.set_title("CIDEr")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("cider_comparison.png")
plt.close()

print("Saved: bleu_comparison.png, rouge_comparison.png, cider_comparison.png")
