"""
Convert a .txt of lines like:
uic_img_1.jpg#1 A dark brown turtle paddles through the water with its limbs .
to:
 - simple jsonl: {"image": "path/uic_img_1.jpg", "caption": "..."}
 - or smol jsonl: {"images":[...], "messages":[{...},...]}

Keeps captions belonging to the same image together when doing train/val split.
"""
import re
import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

IMAGE_LINE_RE = re.compile(r'^(?P<image>[^#\s]+)#\d+\s+(?P<caption>.+)$')

SMOL_SYSTEM_PROMPT = "You are a VLM attached to an underwater robot. Describe the scene. Be concise but thorough."
SMOL_USER_PROMPT = "<image> Write a concise caption (1-2 sentences)."

def parse_txt(path):
    groups = defaultdict(list)  # image -> list of captions
    with open(path, 'r', encoding='utf-8') as f:
        for i, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            m = IMAGE_LINE_RE.match(line)
            if not m:
                # fallback: try to split on first space after the '#num'
                # Useful if the regex didn't match (rare)
                try:
                    before, caption = line.split(' ', 1)
                    image = before.split('#', 1)[0]
                    caption = caption.strip()
                except Exception:
                    raise ValueError(f"Unrecognized format on line {i}: {line}")
            else:
                image = m.group('image')
                caption = m.group('caption').strip()
            groups[image].append(caption)
    return groups

def to_simple_examples(groups, img_root=None):
    examples = []
    for img, caps in groups.items():
        img_path = str(Path(img_root) / img) if img_root else img
        for c in caps:
            examples.append({"image": img_path, "caption": c})
    return examples

def to_smol_examples(groups, img_root=None):
    examples = []
    for img, caps in groups.items():
        img_path = str(Path(img_root) / img) if img_root else img
        for c in caps:
            obj = {
                "images": [img_path],
                "messages": [
                    {"role": "system", "content": [SMOL_SYSTEM_PROMPT]},
                    {"role": "user",   "content": ["<image>", "Write a concise caption (1-2 sentences)."]},
                    {"role": "assistant", "content": [c]}
                ]
            }
            examples.append(obj)
    return examples

def split_by_image(groups, train_frac=0.9, seed=42):
    random.seed(seed)
    images = list(groups.keys())
    random.shuffle(images)
    n_train = int(len(images) * train_frac)
    train_imgs = set(images[:n_train])
    train_groups = {img: groups[img] for img in train_imgs}
    val_groups = {img: groups[img] for img in images[n_train:]}
    return train_groups, val_groups

def write_jsonl(objs, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        for o in objs:
            f.write(json.dumps(o, ensure_ascii=False) + '\n')

def main():
    p = argparse.ArgumentParser(description="Convert caption .txt -> JSONL for SmolVLM / HF datasets")
    p.add_argument('txt', help='input .txt (one caption per line)')
    p.add_argument('--img-root', default='', help='optional path prefix to prepend to image filenames')
    p.add_argument('--out-dir', default='out_data', help='output directory')
    p.add_argument('--format', choices=['simple', 'smol'], default='smol',
                   help='simple: {"image","caption"} OR smol: SmolVLM chat format')
    p.add_argument('--split', action='store_true', help='do train/val split by image (default 90/10)')
    p.add_argument('--train-frac', type=float, default=0.9, help='train fraction when --split used')
    p.add_argument('--seed', type=int, default=42, help='random seed for splitting')
    args = p.parse_args()

    groups = parse_txt(args.txt)
    if len(groups) == 0:
        raise SystemExit("No data parsed from input. Check format.")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.split:
        train_g, val_g = split_by_image(groups, train_frac=args.train_frac, seed=args.seed)
        if args.format == 'simple':
            train_examples = to_simple_examples(train_g, img_root=args.img_root)
            val_examples = to_simple_examples(val_g, img_root=args.img_root)
        else:
            train_examples = to_smol_examples(train_g, img_root=args.img_root)
            val_examples = to_smol_examples(val_g, img_root=args.img_root)

        write_jsonl(train_examples, out / 'train.jsonl')
        write_jsonl(val_examples, out / 'validation.jsonl')
        print(f"Wrote {len(train_examples)} train and {len(val_examples)} val examples to {out.resolve()}")
    else:
        if args.format == 'simple':
            examples = to_simple_examples(groups, img_root=args.img_root)
            write_jsonl(examples, out / 'data.jsonl')
        else:
            examples = to_smol_examples(groups, img_root=args.img_root)
            write_jsonl(examples, out / 'data.jsonl')
        print(f"Wrote {len(examples)} examples to {out.resolve()}")

    # print small preview
    preview_count = min(5, 50)
    print("\nPreview (first few lines):")
    with open(out / ('train.jsonl' if args.split else 'data.jsonl'), 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= preview_count:
                break
            print(line.strip())

if __name__ == '__main__':
    main()
