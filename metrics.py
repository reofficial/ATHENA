# metrics.py
import json
from collections import defaultdict
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice

predictions_path = "./test_predictions/predictions_LoRA32_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json"
# /home/RE/ATHENA_Thesis/Finetuning/test_predictions/predictions_LoRA16_DoRATrue_VLMSalesforce-blip2-opt-2.7b.json
# /home/RE/ATHENA_Thesis/Finetuning/test_predictions/predictions_LoRA16_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct.json
references_path = "./dataset/UIC-captions.txt"

# predictions
with open(predictions_path, "r") as f:
    predictions = json.load(f)

# ground truth
references = defaultdict(list)
with open(references_path, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        key, caption = line.split(" ", 1)
        img_name = key.split("#")[0]  
        references[img_name].append(caption)

common_keys = set(predictions.keys())
refs_filtered = {k: references[k] for k in common_keys if k in references}
hypotheses = {k: [predictions[k]] for k in common_keys if k in references}

missing_refs = common_keys - refs_filtered.keys()
if missing_refs:
    print(f"Warning: no references for images: {missing_refs}")

# BLEU
bleu_scorer = Bleu(4)
bleu_scores, _ = bleu_scorer.compute_score(refs_filtered, hypotheses)
print("\nBLEU Scores")
print(f"BLEU-1: {bleu_scores[0]:.4f}")
print(f"BLEU-2: {bleu_scores[1]:.4f}")
print(f"BLEU-3: {bleu_scores[2]:.4f}")
print(f"BLEU-4: {bleu_scores[3]:.4f}")


# Rouge-L
rouge_scorer = Rouge()
rouge_score, _ = rouge_scorer.compute_score(refs_filtered, hypotheses)
print(f"\nROUGE-L: {rouge_score:.4f}")

# CIDEr
cider_scorer = Cider()
cider_score, _ = cider_scorer.compute_score(refs_filtered, hypotheses)
print(f"\nCIDEr: {cider_score:.4f}")

# SPICE
try:
    spice_scorer = Spice()
    spice_score, _ = spice_scorer.compute_score(refs_filtered, hypotheses)
    print(f"\nSPICE: {spice_score:.4f}")
except Exception as e:
    print("\nSPICE metric not available (requires Java):", e)



# METEOR
meteor_scorer = Meteor()
meteor_score, _ = meteor_scorer.compute_score(refs_filtered, hypotheses)
print(f"\nMETEOR: {meteor_score:.4f}")