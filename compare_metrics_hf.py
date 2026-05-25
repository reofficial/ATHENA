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
    ("LoRA8", False, "SmolVLM", "./test_predictions/predictions_LoRA8_DoRAFalse_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA16", False, "SmolVLM", "./test_predictions/predictions_LoRA16_DoRAFalse_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA32", False, "SmolVLM", "./test_predictions/predictions_LoRA32_DoRAFalse_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA64", False, "SmolVLM", "./test_predictions/predictions_LoRA64_DoRAFalse_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA8", True, "SmolVLM", "./test_predictions/predictions_LoRA8_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA16", True, "SmolVLM", "./test_predictions/predictions_LoRA16_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA32", True, "SmolVLM", "./test_predictions/predictions_LoRA32_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA64", True, "SmolVLM", "./test_predictions/predictions_LoRA64_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json"),
    ("LoRA8", False, "Qwen3.5", "./test_predictions/predictions_LoRA8_DoRAFalse_Qwen3.5VL2B_PreprocessingTrue.json"),
    ("LoRA16", False, "Qwen3.5", "./test_predictions/predictions_LoRA16_DoRAFalse_Qwen3.5VL2B_PreprocessingTrue.json"),
    ("LoRA32", False, "Qwen3.5", "./test_predictions/predictions_LoRA32_DoRAFalse_Qwen3.5VL2B_PreprocessingTrue.json"),
    ("LoRA64", False, "Qwen3.5", "./test_predictions/predictions_LoRA64_DoRAFalse_Qwen3.5VL2B_PreprocessingTrue.json"),
    ("LoRA8", True, "Qwen3.5", "./test_predictions/predictions_LoRA8_DoRATrue_Qwen3.5VL2B_PreprocessingTrue.json"),
    ("LoRA16", True, "Qwen3.5", "./test_predictions/predictions_LoRA16_DoRATrue_Qwen3.5VL2B_PreprocessingTrue.json"),
    ("LoRA32", True, "Qwen3.5", "./test_predictions/predictions_LoRA32_DoRATrue_Qwen3.5VL2B_PreprocessingTrue.json"),
    ("LoRA64", True, "Qwen3.5", "./test_predictions/predictions_LoRA64_DoRATrue_Qwen3.5VL2B_PreprocessingTrue.json"),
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

# Print results table per model
for model in ["BLIP-2", "SmolVLM", "Qwen3.5"]:
    print(f"\n{'='*70}")
    print(f"Model: {model}")
    print(f"{'='*70}")
    print(f"{'Config':<20} {'BLEU-1':>8} {'BLEU-2':>8} {'BLEU-3':>8} {'BLEU-4':>8} {'ROUGE-L':>8} {'CIDEr':>8}")
    print(f"{'-'*70}")
    for lora in ["LoRA8", "LoRA16", "LoRA32"]:
        for dora in [False, True]:
            key = (lora, dora, model)
            if key in results:
                s = results[key]
                label = f"{lora} DoRA={'Y' if dora else 'N'}"
                print(f"{label:<20} {s['BLEU-1']:>8.4f} {s['BLEU-2']:>8.4f} {s['BLEU-3']:>8.4f} {s['BLEU-4']:>8.4f} {s['ROUGE-L']:>8.4f} {s['CIDEr']:>8.4f}")


# Plotting
metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr"]
lora_levels = ["LoRA8", "LoRA16", "LoRA32"]

for lora in lora_levels:
    val = results.get((lora, False, "BLIP-2"), {}).get("BLEU-1", "MISSING")
    print(f"BLIP-2 DoRA=False {lora} BLEU-1: {val}")

x = np.arange(len(lora_levels))
width = 0.13  # reduce from 0.2
fig, axes = plt.subplots(2, 3, figsize=(24, 10))  # wider figure

axes = axes.flatten()

# Define the order of bars: (model, DoRA)
bar_order = [
    ("BLIP-2", False), ("BLIP-2", True),
    ("SmolVLM", False), ("SmolVLM", True),
    ("Qwen3.5", False), ("Qwen3.5", True)  # Add this
]

for ax, metric in zip(axes, metrics):
    for j, (model, dora) in enumerate(bar_order):
        vals = [results.get((lora, dora, model), {metric: 0})[metric] for lora in lora_levels]
        shift = (j - 2.5) * width
        ax.bar(x + shift, vals, width, label=f"{model} DoRA={dora}")
    ax.set_xticks(x)
    ax.set_xticklabels(lora_levels)
    ax.set_title(metric)
    # No ax.legend() here

# Shared legend below the plots
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=6, fontsize=9, bbox_to_anchor=(0.5, 0.01))

plt.suptitle("Metrics Comparison Across LoRA & DoRA for BLIP-2 vs SmolVLM vs Qwen3.5", fontsize=16)
plt.tight_layout()
plt.subplots_adjust(top=0.92, bottom=0.08)  # leave room at bottom for legend
plt.savefig("metrics_comparison_hf.png", bbox_inches='tight')