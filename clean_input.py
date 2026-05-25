import json
import os
from PIL import Image

input_folder = "./data"
output_folder = "./data_blip"
os.makedirs(output_folder, exist_ok=True)

for split_file in ["test.jsonl"]:
    input_path = os.path.join(input_folder, split_file)
    output_path = os.path.join(output_folder, split_file)

    preprocessed_data = []

    with open(input_path, "r") as f_in:
        for line in f_in:
            entry = json.loads(line)
            image_path = entry["images"][0]  
            caption = entry["messages"][-1]["content"][0]  

            image = Image.open(image_path)

            preprocessed_data.append({
                "image": image,      
                "caption": caption
            })

    with open(output_path, "w") as f_out:
        for item in preprocessed_data:
            json.dump({
                "image": item["image"].filename,  
                "caption": item["caption"]
            }, f_out)
            f_out.write("\n")

    print(f"Preprocessed {split_file} -> {output_path}")
