import json
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider

predictions_path = "./test_predictions/predictions_LoRA32_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct_PreprocessingFalse.json"
references_path  = "./dataset/UIC-captions.txt"
n_bootstrap = 1000

with open(predictions_path, "r") as f:
    predictions = json.load(f)

references = defaultdict(list)
with open(references_path, "r") as f:
    for line in f:
        key, caption = line.strip().split(" ", 1)
        references[key.split("#")[0]].append(caption)

keys = [k for k in predictions if k in references]


def bootstrap_iter(_):
    # Scorers must be instantiated inside the worker (not picklable across all versions)
    sample = np.random.choice(keys, size=len(keys), replace=True).tolist()
    refs  = {k: references[k]    for k in sample}
    hypos = {k: [predictions[k]] for k in sample}

    b, _ = Bleu(4).compute_score(refs, hypos)
    r, _ = Rouge().compute_score(refs, hypos)
    c, _ = Cider().compute_score(refs, hypos)
    return b[3], r, c


bleu4_runs, rouge_runs, cider_runs = [], [], []

with ProcessPoolExecutor(max_workers=10) as executor:
    futures = [executor.submit(bootstrap_iter, i) for i in range(n_bootstrap)]
    for future in as_completed(futures):
        b4, r, c = future.result()
        bleu4_runs.append(b4)
        rouge_runs.append(r)
        cider_runs.append(c)

print(f"BLEU-4:  {np.mean(bleu4_runs):.4f} ± {np.std(bleu4_runs):.4f}")
print(f"ROUGE-L: {np.mean(rouge_runs):.4f} ± {np.std(rouge_runs):.4f}")
print(f"CIDEr:   {np.mean(cider_runs):.4f} ± {np.std(cider_runs):.4f}")