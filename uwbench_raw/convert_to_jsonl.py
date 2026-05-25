import json

SPLITS = [
    ("UWBench_train_Caption.json", "UWBench_train_Caption.jsonl", "train"),
    ("UWBench_val_Caption.json",   "UWBench_val_Caption.jsonl",   "train"),
    ("UWBench_EVAL_Caption.json",  "UWBench_eval_Caption.jsonl",  "test"),
]

SYSTEM_PROMPT = ""
USER_PROMPT = "Describe the image in detail"

for in_path, out_path, split in SPLITS:
    img_dir = f"uwbench_raw/images/{split}"

    with open(in_path, "r") as f:
        data = json.load(f)

    with open(out_path, "w") as f:
        for entry in data:
            record = {
                "images": [f"{img_dir}/{entry['image_id']}"],
                "messages": [
                    {
                        "role": "system",
                        "content": [SYSTEM_PROMPT]
                    },
                    {
                        "role": "user",
                        "content": ["<image>", USER_PROMPT]
                    },
                    {
                        "role": "assistant",
                        "content": [entry["ground_truth"]]
                    }
                ]
            }
            f.write(json.dumps(record) + "\n")

    print(f"[{split:5s}] {in_path} -> {out_path}  ({len(data)} samples)")