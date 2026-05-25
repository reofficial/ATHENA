import json
import random

SEED = 42
VAL_RATIO = 0.1

ALL_PATH = "UWBench_all_Caption.json"
EVAL_PATH = "UWBench_EVAL_Caption.json"
TRAIN_PATH = "UWBench_train_Caption.json"
VAL_PATH = "UWBench_val_Caption.json"

with open(ALL_PATH, "r") as f:
    all_data = json.load(f)

with open(EVAL_PATH, "r") as f:
    eval_data = json.load(f)

eval_ids = {entry["image_id"] for entry in eval_data}

train_val_data = [entry for entry in all_data if entry["image_id"] not in eval_ids]

random.seed(SEED)
random.shuffle(train_val_data)

val_size = int(len(train_val_data) * VAL_RATIO)
val_data = train_val_data[:val_size]
train_data = train_val_data[val_size:]

with open(TRAIN_PATH, "w") as f:
    json.dump(train_data, f, indent=4)

with open(VAL_PATH, "w") as f:
    json.dump(val_data, f, indent=4)

print(f"Total samples : {len(all_data)}")
print(f"Eval samples  : {len(eval_data)}")
print(f"Train samples : {len(train_data)}")
print(f"Val samples   : {len(val_data)}")
print(f"Saved train to {TRAIN_PATH}")
print(f"Saved val to   {VAL_PATH}")