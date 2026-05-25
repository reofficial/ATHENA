import json
import random
import os
from collections import defaultdict

def load_and_fix_jsonl(file_paths):
    """
    Loads multiple JSONL files, fixes Windows paths, and returns all entries.
    """
    all_data = []
    print(f"📂 Loading files: {file_paths}")
    
    for path in file_paths:
        if not os.path.exists(path):
            print(f"⚠️ Warning: File not found: {path}")
            continue
            
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                item = json.loads(line)
                
                # FIX: Normalize paths immediately (Windows -> Linux)
                if 'images' in item:
                    item['images'] = [p.replace('\\', '/') for p in item['images']]
                
                all_data.append(item)
                
    print(f"TOTAL ENTRIES LOADED: {len(all_data)}")
    return all_data

def save_jsonl(data, output_path):
    """Saves a list of dicts to JSONL."""
    print(f"💾 Saving {len(data)} entries to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in data:
            f.write(json.dumps(entry) + '\n')

def main():
    # --- CONFIGURATION ---
    input_files = ['ATHENA_Thesis/Finetuning/data/train.jsonl', 'ATHENA_Thesis/Finetuning/data/val.jsonl']
    output_dir = 'data'
    SEED = 42
    
    # Load and Fix
    data = load_and_fix_jsonl(input_files)
    
    # --- GROUP BY IMAGE (Crucial Step) ---
    # This ensures that if 1 image has 5 captions, all 5 go to the same split.
    # We use the image path as the unique key.
    grouped_data = defaultdict(list)
    
    for entry in data:
        # Assuming the first image is the main ID
        img_path = entry['images'][0]
        grouped_data[img_path].append(entry)
    
    unique_images = list(grouped_data.keys())
    print(f"🖼️  Unique Images Found: {len(unique_images)}")
    
    # --- SHUFFLE & SPLIT ---
    random.seed(SEED)
    random.shuffle(unique_images)
    
    total_images = len(unique_images)
    n_train = int(total_images * 0.70)
    n_val = int(total_images * 0.15)
    # The rest goes to test (approx 15%)
    
    train_imgs = unique_images[:n_train]
    val_imgs = unique_images[n_train : n_train + n_val]
    test_imgs = unique_images[n_train + n_val:]
    
    print(f"📊 Split Statistics (by unique image):")
    print(f"   Train: {len(train_imgs)} images")
    print(f"   Val:   {len(val_imgs)} images")
    print(f"   Test:  {len(test_imgs)} images")
    
    # --- FLATTEN BACK TO ENTRIES ---
    train_data = [entry for img in train_imgs for entry in grouped_data[img]]
    val_data = [entry for img in val_imgs for entry in grouped_data[img]]
    test_data = [entry for img in test_imgs for entry in grouped_data[img]]
    
    # --- SAVE ---
    os.makedirs(output_dir, exist_ok=True)
    save_jsonl(train_data, os.path.join(output_dir, 'new_train.jsonl'))
    save_jsonl(val_data, os.path.join(output_dir, 'new_val.jsonl'))
    save_jsonl(test_data, os.path.join(output_dir, 'new_test.jsonl'))
    
    print("\n✅ Done! Data merged, fixed, and reshuffled without leaking captions.")

if __name__ == "__main__":
    main()