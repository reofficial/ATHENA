import json
from collections import defaultdict
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider

# ---- Config ----
predictions_path = "./test_predictions/UWBENCH_predictions_LoRA32_DoRAFalse_Qwen3.5VL2B_PreprocessingTrue.json"
references_path  = "./uwbench_raw/UWBench_EVAL_Caption.json"
top_n = 5  # how many worst cases to show per metric

# ---- Load predictions ----
with open(predictions_path, "r") as f:
    predictions = json.load(f)

# ---- Load references (new JSON format) ----
references = defaultdict(list)
with open(references_path, "r") as f:
    data = json.load(f)          # list of dicts
    for entry in data:
        img_id = entry["image_id"]
        caption = entry["ground_truth"]
        references[img_id].append(caption)

# ---- Filter to common keys ----
common_keys = [k for k in predictions if k in references]

# DEBUG
print(f"Total predictions: {len(predictions)}")
print(f"Total references: {len(references)}")
print(f"Common keys: {len(common_keys)}")
print(f"Sample prediction key: {list(predictions.keys())[0]}")
print(f"Sample reference key: {list(references.keys())[0]}")

refs  = {k: references[k]    for k in common_keys}
hypos = {k: [predictions[k]] for k in common_keys}

# ---- Score per image ----
bleu_scorer  = Bleu(4)
rouge_scorer = Rouge()
cider_scorer = Cider()

_, bleu_per_img  = bleu_scorer.compute_score(refs, hypos)
_, rouge_per_img = rouge_scorer.compute_score(refs, hypos)
_, cider_per_img = cider_scorer.compute_score(refs, hypos)

# bleu_per_img is a list of 4 arrays (one per n-gram); use BLEU-4
bleu4_scores  = dict(zip(common_keys, bleu_per_img[3]))
rouge_scores  = dict(zip(common_keys, rouge_per_img))
cider_scores  = dict(zip(common_keys, cider_per_img))

# ---- Find worst images ----
def worst_n(score_dict, n):
    return sorted(score_dict.items(), key=lambda x: x[1])[:n]

print(f"\n{'='*60}")
print(f"TOP {top_n} WORST IMAGES BY BLEU-4")
print(f"{'='*60}")
for img, score in worst_n(bleu4_scores, top_n):
    print(f"\nImage : {img}")
    print(f"BLEU-4: {score:.4f}")
    print(f"Prediction : {predictions[img]}")
    print(f"References : ")
    for i, r in enumerate(references[img], 1):
        print(f"  GT-{i}: {r}")

print(f"\n{'='*60}")
print(f"TOP {top_n} WORST IMAGES BY ROUGE-L")
print(f"{'='*60}")
for img, score in worst_n(rouge_scores, top_n):
    print(f"\nImage : {img}")
    print(f"ROUGE-L: {score:.4f}")
    print(f"Prediction : {predictions[img]}")
    print(f"References : ")
    for i, r in enumerate(references[img], 1):
        print(f"  GT-{i}: {r}")

print(f"\n{'='*60}")
print(f"TOP {top_n} WORST IMAGES BY CIDEr")
print(f"{'='*60}")
for img, score in worst_n(cider_scores, top_n):
    print(f"\nImage : {img}")
    print(f"CIDEr: {score:.4f}")
    print(f"Prediction : {predictions[img]}")
    print(f"References : ")
    for i, r in enumerate(references[img], 1):
        print(f"  GT-{i}: {r}")

# ---- Also save to JSON for easy inspection ----
output = {}
for img, score in worst_n(cider_scores, top_n):
    output[img] = {
        "prediction": predictions[img],
        "references": references[img],
        "BLEU-4":  bleu4_scores[img],
        "ROUGE-L": rouge_scores[img],
        "CIDEr":   cider_scores[img],
    }

with open("failure_cases_uwbench.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\nSaved worst {top_n} CIDEr cases to failure_cases_uwbench.json")