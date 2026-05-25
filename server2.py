import io
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageFilter
import torch
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
)
from peft import PeftModel
import re
import time
import numpy as np
import cv2
from dataclasses import dataclass
import psutil
from collections import deque
from typing import Any
import threading
from pathlib import Path
from uuid import uuid4
from datetime import datetime
import asyncio
import json
from google import genai

import base64

def image_to_base64(img: Image.Image, format: str = "JPEG") -> str:
    """Converts a PIL Image to a Base64 data URI string for the frontend."""
    buffered = io.BytesIO()
    img.save(buffered, format=format)
    img_bytes = buffered.getvalue()
    b64_str = base64.b64encode(img_bytes).decode('utf-8')
    return f"data:image/{format.lower()};base64,{b64_str}"


print("Initializing fine-tuned model server with preprocessing pipeline...")

# ─────────────────────────────────────────────────────────────────────────────
# Model paths
# ─────────────────────────────────────────────────────────────────────────────
base_model_id       = "HuggingFaceTB/SmolVLM-Instruct"
adapter_path        = "./finetuned_model_LoRA32_DoRATrue_VLMHuggingFaceTB-SmolVLM-Instruct"

blip_base_model_id  = "Salesforce/blip2-opt-2.7b"
blip_adapter_path   = "./finetuned_model_LoRA64_DoRATrue_VLMSalesforce-blip2-opt-2.7b"

qwen3_base_model_id  = "Qwen/Qwen3-VL-2B-Instruct"   # base for the LoRA adapter below
qwen3_adapter_path   = "./finetuned_model_LoRA16_DoRAFalse_Qwen3VL2B"

qwen_base_model_id  = "Qwen/Qwen3.5-2B"   # base for the LoRA adapter below
qwen_adapter_path   = "./UWBENCH_finetuned_model_LoRA8_DoRATrue_Qwen3.5VL2B_PreprocessingTrue"

# ── Gemma (Google API – not loaded locally) ───────────────────────────────────
GOOGLE_API_KEY = "AIzaSyDTMk2QrQGJj_OS6ji39AYlyoSOtjAK7dw"   # <-- fill in your key
GEMMA_MODEL    = "gemma-3-27b-it"


# ─────────────────────────────────────────────────────────────────────────────
# Colour-space helpers (from seathru)
# ─────────────────────────────────────────────────────────────────────────────
def rgb2ycbcr(im):
    xform = np.array([[.299,.587,.114],[-.1687,-.3313,.5],[.5,-.4187,-.0813]])
    ycbcr = im.dot(xform.T)
    ycbcr[:,:,1:] += 128
    return ycbcr

def ycbcr2rgb(im):
    xform = np.array([[1,0,1.402],[1,-0.34414,-0.71414],[1,1.772,0]])
    rgb = im.astype(np.float64)
    rgb[:,:,1:] -= 128
    rgb = rgb.dot(xform.T)
    np.putmask(rgb, rgb>255, 255)
    np.putmask(rgb, rgb<0,   0)
    return np.uint8(rgb)


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing pipeline
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class PreprocessingConfig:
    """Configurable preprocessing pipeline"""
    target_size: tuple = (224, 224)
    normalization_mean: tuple = (0.485, 0.456, 0.406)
    normalization_std: tuple = (0.229, 0.224, 0.225)
    enable_acc: bool = True
    enable_dcp: bool = True
    enable_white_balance: bool = True
    enable_contrast_enhance: bool = True
    enable_sharpening: bool = False
    enable_histogram_eq: bool = False
    enable_tone_mapping: bool = False
    enable_gamma_correction: bool = False
    gamma_value: float = 1.0
    jpeg_quality: int = 95
    enable_saturation_adjust: bool = False
    enable_highpass_fusion: bool = False
    highpass_strength: float = 1.0
    saturation_factor: float = 1.0
    max_image_size: tuple = (1024, 1024)


class ImagePreprocessor:
    """Scalable image preprocessing pipeline for underwater images"""

    def __init__(self, config: PreprocessingConfig):
        self.config = config

    def preprocess(self, image: Image.Image) -> tuple[Image.Image, dict]:
        original_size = image.size
        print(f"Original image size: {original_size}")
        image = self._constrain_size(image)
        image = self._resize_image(image)
        image, image_dict = self._apply_enhancements(image)
        print(f"Processed image size: {image.size}")
        return image, image_dict

    def _constrain_size(self, image: Image.Image) -> Image.Image:
        max_width, max_height = self.config.max_image_size
        if image.width > max_width or image.height > max_height:
            image.thumbnail(self.config.max_image_size, Image.Resampling.LANCZOS)
            print(f"Constrained image to: {image.size}")
        return image

    def _apply_enhancements(self, image: Image.Image) -> tuple[Image.Image, dict]:
        image_dict = {}
        if self.config.enable_acc:
            image = self._attenuated_channel_compensation(image)
            image_dict['acc'] = image.copy()
        if self.config.enable_dcp:
            image = self._dcp_dehaze(image)
            image_dict['dcp'] = image.copy()
        if self.config.enable_white_balance:
            image = self._white_balance(image)
            image_dict['white_balance'] = image.copy()
        if self.config.enable_tone_mapping:
            image = self._tone_mapping(image)
            image_dict['tone_mapping'] = image.copy()
        if self.config.enable_saturation_adjust:
            image = self._adjust_saturation_hsl(image)
            image_dict['saturation_adjust'] = image.copy()
        if self.config.enable_contrast_enhance:
            image = self._enhance_contrast(image)
            image_dict['contrast_enhance'] = image.copy()
        if self.config.enable_gamma_correction:
            image = self._gamma_correction(image)
            image_dict['gamma_correction'] = image.copy()
        if self.config.enable_highpass_fusion:
            image = self._high_pass_fusion(image)
            image_dict['highpass_fusion'] = image.copy()
        if self.config.enable_sharpening:
            image = image.filter(ImageFilter.SHARPEN)
            image_dict['sharpening'] = image.copy()
        if self.config.enable_histogram_eq:
            image = self._histogram_equalization(image)
            image_dict['histogram_eq'] = image.copy()
        return image, image_dict

    def _enhance_contrast(self, image: Image.Image) -> Image.Image:
        img_array = np.array(image)
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8,8))
        l_enhanced = clahe.apply(l)
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        enhanced_array = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
        return Image.fromarray(enhanced_array)

    def _histogram_equalization(self, image: Image.Image) -> Image.Image:
        img_array = np.array(image)
        yuv = cv2.cvtColor(img_array, cv2.COLOR_RGB2YUV)
        y, u, v = cv2.split(yuv)
        y_eq = cv2.equalizeHist(y)
        yuv_eq = cv2.merge([y_eq, u, v])
        enhanced_array = cv2.cvtColor(yuv_eq, cv2.COLOR_YUV2RGB)
        return Image.fromarray(enhanced_array)

    def _resize_image(self, image: Image.Image) -> Image.Image:
        if image.size != self.config.target_size:
            image = image.resize(self.config.target_size, Image.Resampling.LANCZOS)
        return image

    def _attenuated_channel_compensation(self, image: Image.Image) -> Image.Image:
        img_array = np.array(image).astype(np.float64) / 255.0
        Ba = img_array * 0.1
        Da = img_array - Ba
        Da = np.clip(Da, 0, 1)
        att = np.zeros_like(Da)
        Ja = Da * np.exp(att)
        Ja = Ja / np.max(Ja)
        Ja *= 255
        return Image.fromarray(Ja.astype(np.uint8))

    def _white_balance(self, image: Image.Image, blue_thresh: float = 1.5) -> Image.Image:
        img_array = np.array(image).astype(np.float64)
        mean_r = np.mean(img_array[:,:,0])
        mean_g = np.mean(img_array[:,:,1])
        mean_b = np.mean(img_array[:,:,2])
        blue_ratio = mean_b / ((mean_r + mean_g) / 2)
        if blue_ratio <= blue_thresh:
            return image
        alpha = 1.0
        ycbcr = rgb2ycbcr(img_array)
        yc = [np.mean(ycbcr[:, :, i]) for i in range(3)]
        luminance = ycbcr[:, :, 0]
        lum_norm = luminance / 255.0
        mask = np.clip((lum_norm - 0.1)/0.4, 0, 1)[..., None]
        ycbcr_corrected = ycbcr.copy()
        for i in (1,2):
            corrected_channel = np.clip(ycbcr[:,:,i] + alpha*(128 - yc[i]), 0, 255)
            ycbcr_corrected[:,:,i] = ycbcr[:,:,i]*(1-mask.squeeze()) + corrected_channel*mask.squeeze()
        rgb_balanced = ycbcr2rgb(ycbcr_corrected)
        rgb_balanced = np.clip(rgb_balanced, 0, 255).astype(np.uint8)
        return Image.fromarray(rgb_balanced)

    def _gamma_correction(self, image: Image.Image) -> Image.Image:
        gamma = self.config.gamma_value
        if gamma <= 0:
            raise ValueError("Gamma must be > 0")
        img_array = np.array(image).astype(np.float32) / 255.0
        img_corrected = np.power(img_array, gamma)
        img_corrected = np.clip(img_corrected * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(img_corrected)

    def _tone_mapping(self, image: Image.Image) -> Image.Image:
        img = np.array(image).astype(np.float32) / 255.0
        tonemap = cv2.createTonemapReinhard(gamma=0.5, intensity=0.0, light_adapt=0.2, color_adapt=0.0)
        mapped = tonemap.process(img)
        mapped = np.clip(mapped * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(mapped)

    def _adjust_saturation_hsl(self, image: Image.Image) -> Image.Image:
        import colorsys
        saturation_factor = self.config.saturation_factor
        img = np.array(image).astype(np.float32) / 255.0
        hls_img = np.zeros_like(img)
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                r, g, b = img[i, j]
                h, l, s = colorsys.rgb_to_hls(r, g, b)
                s = np.clip(s * saturation_factor, 0, 1)
                r2, g2, b2 = colorsys.hls_to_rgb(h, l, s)
                hls_img[i, j] = [r2, g2, b2]
        hls_img = (hls_img * 255).astype(np.uint8)
        return Image.fromarray(hls_img)

    def _dcp_dehaze(self, image: Image.Image) -> Image.Image:
        img = np.array(image).astype(np.float32) / 255.0
        patch = 15
        min_channel = np.min(img, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
        dark = cv2.erode(min_channel, kernel)
        numpx = img.shape[0] * img.shape[1]
        top_px = int(max(numpx * 0.001, 1))
        flat_dark = dark.reshape(-1)
        idx = np.argpartition(flat_dark, -top_px)[-top_px:]
        brightest = img.reshape(-1, 3)[idx]
        A = np.percentile(brightest, 90, axis=0)
        A = np.clip(A, 0.6, 1.0)
        omega = 0.90
        norm_img = img / A
        min_norm = np.min(norm_img, axis=2)
        raw_t = 1 - omega * cv2.erode(min_norm, kernel)
        guided = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        refined_t = cv2.ximgproc.guidedFilter(guide=guided, src=raw_t.astype(np.float32), radius=40, eps=1e-3)
        refined_t = np.clip(refined_t, 0.1, 0.95)
        t = refined_t[..., None]
        J = (img - A) / t + A
        J = np.clip(J * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(J)

    def _high_pass_fusion(self, image: Image.Image) -> Image.Image:
        img_array = np.array(image).astype(np.float32)
        blurred = cv2.GaussianBlur(img_array, (0, 0), sigmaX=3)
        high_pass = img_array - blurred
        fused = img_array + self.config.highpass_strength * high_pass
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        return Image.fromarray(fused)


# ─────────────────────────────────────────────────────────────────────────────
# Initialise preprocessing pipeline
# ─────────────────────────────────────────────────────────────────────────────
preprocessing_config = PreprocessingConfig(
    target_size=(224, 224),
    enable_acc=True,
    enable_dcp=False,
    enable_white_balance=True,
    enable_gamma_correction=True,
    gamma_value=1.02,
    enable_tone_mapping=True,
    enable_saturation_adjust=True,
    saturation_factor=1.25,
    enable_contrast_enhance=True,
    enable_sharpening=False,
    enable_highpass_fusion=True,
    highpass_strength=0.1,
    enable_histogram_eq=False,
)
preprocessor = ImagePreprocessor(preprocessing_config)

SAVED_IMAGES_DIR = Path("./processed_images")
SAVED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
print(f"Processed images will be saved to: {SAVED_IMAGES_DIR.resolve()}")


# ─────────────────────────────────────────────────────────────────────────────
# Shared quantisation config
# ─────────────────────────────────────────────────────────────────────────────
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)


# ─────────────────────────────────────────────────────────────────────────────
# Model 1 – SmolVLM (Project ATHENA)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading SmolVLM processor...")
processor = AutoProcessor.from_pretrained(adapter_path)

print("Loading SmolVLM base model...")
model = AutoModelForImageTextToText.from_pretrained(
    base_model_id,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    _attn_implementation="sdpa",
)
print("Applying SmolVLM fine-tuned adapter...")
model = PeftModel.from_pretrained(model, adapter_path)
model.eval()


# ─────────────────────────────────────────────────────────────────────────────
# Model 2 – BLIP-2 (LoRA)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading BLIP-2 processor...")
blip_processor = AutoProcessor.from_pretrained(blip_adapter_path)

print("Loading BLIP-2 base model...")
blip_model = AutoModelForImageTextToText.from_pretrained(
    blip_base_model_id,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
print("Applying BLIP-2 fine-tuned adapter...")
blip_model = PeftModel.from_pretrained(blip_model, blip_adapter_path)
blip_model.eval()


# ─────────────────────────────────────────────────────────────────────────────
# Model 3 – Qwen3-VL-2B (LoRA, DoRA=False)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading Qwen processor...")
qwen_processor = AutoProcessor.from_pretrained(qwen_adapter_path)

print("Loading Qwen base model...")
qwen_model = AutoModelForImageTextToText.from_pretrained(
    qwen_base_model_id,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    _attn_implementation="sdpa",
)
print("Applying Qwen fine-tuned adapter...")
qwen_model = PeftModel.from_pretrained(qwen_model, qwen_adapter_path)
qwen_model.eval()

# ─────────────────────────────────────────────────────────────────────────────
# Model 3b – Qwen3-VL-2B (LoRA, DoRA=False)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading Qwen3-VL processor...")
qwen3_processor = AutoProcessor.from_pretrained(qwen3_adapter_path)

print("Loading Qwen3-VL base model...")
qwen3_model = AutoModelForImageTextToText.from_pretrained(
    qwen3_base_model_id,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    _attn_implementation="sdpa",
)
print("Applying Qwen3-VL fine-tuned adapter...")
qwen3_model = PeftModel.from_pretrained(qwen3_model, qwen3_adapter_path)
qwen3_model.eval()


# ─────────────────────────────────────────────────────────────────────────────
# Model 4 – Gemma (Google GenAI API – not loaded locally)
# ─────────────────────────────────────────────────────────────────────────────
genai_client = None
if GOOGLE_API_KEY:
    try:
        genai_client = genai.Client(api_key=GOOGLE_API_KEY)
        print("Google GenAI client initialised.")
    except Exception as e:
        print(f"Failed to init Google GenAI client: {e}")
else:
    print("No GOOGLE_API_KEY set – Gemma captions will be skipped.")


# ─────────────────────────────────────────────────────────────────────────────
# Warm-up (SmolVLM only – fastest to warm up)
# ─────────────────────────────────────────────────────────────────────────────
print("Model warm-up...")
dummy_image = Image.new('RGB', (224, 224), color='red')
dummy_image, _ = preprocessor.preprocess(dummy_image)

dummy_messages = [
    {"role": "system",  "content": "You are a VLM attached to an underwater robot. Describe the scene."},
    {"role": "user",    "content": "<image>\nDescribe this image."},
]
warmup_text = '\n'.join(
    f"System: {m['content']}" if m['role'] == 'system' else f"User: {m['content']}"
    for m in dummy_messages
) + '\nAssistant:'

with torch.no_grad():
    warmup_inputs = processor(text=warmup_text, images=[dummy_image], return_tensors="pt")
    warmup_inputs = {k: v.to(model.device) for k, v in warmup_inputs.items()}
    _ = model.generate(**warmup_inputs, max_new_tokens=50, do_sample=False,
                       pad_token_id=processor.tokenizer.eos_token_id)

print("All models ready!")


# ─────────────────────────────────────────────────────────────────────────────
# Runtime metrics helpers
# ─────────────────────────────────────────────────────────────────────────────
_metrics_lock = threading.Lock()
GEN_WINDOW = 128
gen_times = deque(maxlen=GEN_WINDOW)
request_count = 0
total_generation_time = 0.0

def record_generation_time(seconds: float):
    global request_count, total_generation_time
    with _metrics_lock:
        gen_times.append(seconds)
        request_count += 1
        total_generation_time += seconds

def get_generation_stats():
    with _metrics_lock:
        cnt = len(gen_times)
        avg  = (sum(gen_times) / cnt) if cnt else 0.0
        p50  = sorted(gen_times)[int(0.5*cnt)]      if cnt else 0.0
        p95  = sorted(gen_times)[int(0.95*cnt)-1]   if cnt and int(0.95*cnt) > 0 else (max(gen_times) if cnt else 0.0)
        return {
            "requests_recorded": request_count,
            "window_size": GEN_WINDOW,
            "recent_count": cnt,
            "avg_generation_s": avg,
            "p50_generation_s": p50,
            "p95_generation_s": p95,
            "last_generation_s": gen_times[-1] if cnt else None,
        }

def sizeof_fmt(num, suffix="B"):
    for unit in ["","K","M","G","T","P"]:
        if abs(num) < 1024.0:
            return f"{num:.2f}{unit}{suffix}"
        num /= 1024.0
    return f"{num:.2f}Y{suffix}"

def compute_param_stats(m: torch.nn.Module) -> Dict[str, Any]:
    total_params = trainable_params = nominal_bytes = 0
    for p in m.parameters():
        numel = p.numel()
        total_params += numel
        if p.requires_grad:
            trainable_params += numel
        try:
            nominal_bytes += numel * p.element_size()
        except Exception:
            nominal_bytes += numel * 4
    estimated_4bit_bytes = total_params * 0.5
    fourbit_modules = sum(
        1 for _, mod in m.named_modules()
        if any(k in mod.__class__.__name__.lower() for k in ("4bit","bnb","quant"))
    )
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "nominal_bytes": int(nominal_bytes),
        "nominal_bytes_human": sizeof_fmt(nominal_bytes),
        "estimated_4bit_bytes": int(estimated_4bit_bytes),
        "estimated_4bit_bytes_human": sizeof_fmt(estimated_4bit_bytes),
        "quantized_module_candidates": fourbit_modules,
    }


# ---------------------------------------------------------------------------
# Inference functions  (each returns (caption, inference_seconds))
# ---------------------------------------------------------------------------
def run_athena_inference(image: Image.Image, text_prompt: str) -> tuple[str, float]:
    """SmolVLM (Project ATHENA) - blocking, run in thread."""
    t0 = time.time()
    messages = [
        {"role": "system", "content": "You are a VLM attached to an underwater robot. Describe the scene."},
        {"role": "user",   "content": f"<image>\n{text_prompt}"},
    ]
    prompt = '\n'.join(
        f"System: {m['content']}" if m['role'] == 'system' else f"User: {m['content']}"
        for m in messages
    ) + '\nAssistant:'

    inputs = processor(text=prompt, images=[image], return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id,
            num_beams=1,
        )

    generated_text = processor.decode(generated_ids[0], skip_special_tokens=True)
    if 'Assistant:' in generated_text:
        clean_response = generated_text.split('Assistant:')[-1].strip()
    else:
        clean_response = generated_text

    clean_response = re.sub(r'<[^>]+>', '', clean_response)
    clean_response = re.sub(r'User:.*?(\n|$)', '', clean_response)
    if '.' in clean_response:
        clean_response = clean_response.split('.')[0] + '.'
    return clean_response.strip(), round(time.time() - t0, 2)


def run_blip_inference(image: Image.Image) -> tuple[str, float]:
    """BLIP-2 LoRA - blocking, run in thread."""
    t0 = time.time()
    inputs = blip_processor(images=image, return_tensors="pt")
    inputs = {k: v.to(blip_model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = blip_model.generate(
            **inputs,
            max_new_tokens=128,
            num_beams=1,
            eos_token_id=blip_processor.tokenizer.eos_token_id,
            pad_token_id=blip_processor.tokenizer.pad_token_id,
            repetition_penalty=1.2,
        )

    caption = blip_processor.decode(generated_ids[0], skip_special_tokens=True)
    caption = re.sub(r"(-?\d+[-\d]*)+", "", caption).strip()
    caption = re.sub(r"\s+([?.!,])", r"\1", caption)
    if len(caption) > 0:
        caption = caption[0].upper() + caption[1:]
    if '.' in caption:
        caption = caption.split('.')[0].strip() + '.'
    if not caption.endswith(('.', '!', '?')):
        caption += "."
    return caption, round(time.time() - t0, 2)


def run_qwen_inference(image: Image.Image, text_prompt: str) -> tuple[str, float]:
    """Qwen3-VL-2B LoRA - blocking, run in thread."""
    t0 = time.time()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": text_prompt},
            ],
        }
    ]

    text = qwen_processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = qwen_processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(qwen_model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = qwen_model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            num_beams=1,
            pad_token_id=qwen_processor.tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = generated_ids[:, input_len:]
    caption = qwen_processor.decode(new_tokens[0], skip_special_tokens=True).strip()

    if '.' in caption:
        caption = caption.split('.')[0].strip() + '.'
    if not caption.endswith(('.', '!', '?')):
        caption += "."
    return caption, round(time.time() - t0, 2)

def run_qwen3_inference(image: Image.Image, text_prompt: str) -> tuple[str, float]:
    """Qwen3-VL-2B LoRA - blocking, run in thread."""
    t0 = time.time()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": text_prompt},
            ],
        }
    ]

    text = qwen3_processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = qwen3_processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(qwen3_model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = qwen3_model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            num_beams=1,
            pad_token_id=qwen3_processor.tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = generated_ids[:, input_len:]
    caption = qwen3_processor.decode(new_tokens[0], skip_special_tokens=True).strip()

    if '.' in caption:
        caption = caption.split('.')[0].strip() + '.'
    if not caption.endswith(('.', '!', '?')):
        caption += "."
    return caption, round(time.time() - t0, 2)

def run_gemma_inference(image: Image.Image, text_prompt: str) -> tuple[str, float]:
    """Gemma via Google GenAI API - blocking, run in thread."""
    t0 = time.time()

    if not genai_client:
        return "(Gemma unavailable - no API key configured.)", 0.0

    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    prompt = (
        "You are a vision system on an underwater robot. "
        "Output exactly one factual sentence describing what you see in this image. "
        "No options, no preamble, no formatting. Just the single sentence."
    )

    try:
        response = genai_client.models.generate_content(
            model=GEMMA_MODEL,
            contents=[
                {"role": "user", "parts": [
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    {"text": prompt},
                ]},
            ],
        )
        caption = response.text.strip()
    except Exception as e:
        caption = f"(Gemma API error: {e})"

    if caption and '.' in caption:
        caption = caption.split('.')[0].strip() + '.'
    if caption and not caption.endswith(('.', '!', '?')):
        caption += "."
    return caption, round(time.time() - t0, 2)


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────
print(model.dtype)
app = FastAPI(title="Fine-tuned Image-to-Text API with Preprocessing Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def prepare_prompt(text_prompt: str) -> str:
    messages = [
        {"role": "system", "content": "You are a VLM attached to an underwater robot. Describe the scene."},
        {"role": "user",   "content": f"<image>\n{text_prompt}"},
    ]
    return '\n'.join(
        f"System: {m['content']}" if m['role'] == 'system' else f"User: {m['content']}"
        for m in messages
    ) + '\nAssistant:'


@app.post("/describe/")
async def describe_images(
    files: List[UploadFile] = File(...),
    text_prompt: str = "Write a concise caption (1-2 sentences).",
    enable_preprocessing: bool = True,
    save_processed_images: bool = False,
):
    start_time = time.time()
    try:
        f = files[0]
        image_data = await f.read()

        raw_image = Image.open(io.BytesIO(image_data)).convert("RGB")
        processed_image = raw_image.copy()
        base64_images: dict = {}

        if enable_preprocessing:
            processed_image, image_dict = preprocessor.preprocess(processed_image)
            for step_name, img in image_dict.items():
                base64_images[step_name] = image_to_base64(img)
            if save_processed_images:
                try:
                    save_path = SAVED_IMAGES_DIR / f.filename
                    processed_image.save(save_path, format="JPEG", quality=95)
                except Exception as e:
                    print(f"Failed saving image: {e}")
        else:
            base64_images['raw'] = image_to_base64(processed_image)

        print("Starting parallel local inference (3 local + 1 API)...")

        # All five models run concurrently; each returns (caption, elapsed_s)
        athena_task = asyncio.to_thread(run_athena_inference, processed_image, text_prompt)
        blip_task   = asyncio.to_thread(run_blip_inference,   processed_image)
        qwen3_task  = asyncio.to_thread(run_qwen3_inference,  processed_image, text_prompt)
        qwen_task   = asyncio.to_thread(run_qwen_inference,   processed_image, text_prompt)
        gemma_task  = asyncio.to_thread(run_gemma_inference,  processed_image, text_prompt)

        (caption_athena, t_athena), (caption_blip, t_blip), \
        (caption_qwen3,  t_qwen3),  (caption_qwen, t_qwen), \
        (caption_gemma,  t_gemma) = await asyncio.gather(
            athena_task, blip_task, qwen3_task, qwen_task, gemma_task
        )

        def fmt(caption: str, secs: float) -> str:
            return f"{caption} (Inference Time: {secs:.2f}s)"

        total_time = time.time() - start_time
        record_generation_time(total_time)

        return JSONResponse({
            "caption1": fmt(caption_athena, t_athena),
            "model1":   "Project ATHENA (SmolVLM)",
            "caption2": fmt(caption_blip,   t_blip),
            "model2":   "BLIP-2 Opt 2.7b (LoRA)",
            "caption3": fmt(caption_qwen3,  t_qwen3),
            "model3":   "Qwen3-VL-2B (LoRA)",
            "caption4": fmt(caption_qwen,   t_qwen),
            "model4":   "Qwen3.5-2B (LoRA)",
            "caption5": fmt(caption_gemma,  t_gemma),
            "model5":   "Gemma (Google API)",
            "timing":   f"{total_time:.2f}s",
            "intermediate_images": base64_images,
        })

    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/describe/raw")
async def describe_images_raw(
    files: List[UploadFile] = File(...),
    text_prompt: str = (
        "You are a VLM attached to an underwater robot. "
        "Describe the scene in detail. Be concise but thorough. Limit to 3 sentences."
    ),
):
    """Endpoint without preprocessing for comparison."""
    return await describe_images(files, text_prompt, enable_preprocessing=False)


# ─────────────────────────────────────────────────────────────────────────────
# Config endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/preprocessing/config")
async def get_preprocessing_config():
    return {
        "target_size":            preprocessor.config.target_size,
        "enable_acc":             preprocessor.config.enable_acc,
        "enable_dcp":             preprocessor.config.enable_dcp,
        "enable_white_balance":   preprocessor.config.enable_white_balance,
        "enable_contrast_enhance":preprocessor.config.enable_contrast_enhance,
        "enable_sharpening":      preprocessor.config.enable_sharpening,
        "enable_histogram_eq":    preprocessor.config.enable_histogram_eq,
        "max_image_size":         preprocessor.config.max_image_size,
        "enable_tone_mapping":    preprocessor.config.enable_tone_mapping,
        "enable_gamma_correction":preprocessor.config.enable_gamma_correction,
        "gamma_value":            preprocessor.config.gamma_value,
        "enable_saturation_adjust":preprocessor.config.enable_saturation_adjust,
        "saturation_factor":      preprocessor.config.saturation_factor,
        "enable_highpass_fusion": preprocessor.config.enable_highpass_fusion,
        "highpass_strength":      preprocessor.config.highpass_strength,
    }


@app.put("/preprocessing/config")
async def update_preprocessing_config(new_config: PreprocessingConfig):
    global preprocessor
    preprocessor.config = new_config
    return {"message": "Preprocessing configuration updated", "config": new_config}


# ─────────────────────────────────────────────────────────────────────────────
# Health / metrics endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {"message": "Fine-tuned SmolVLM server with preprocessing pipeline"}


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models": [
            "Project ATHENA (SmolVLM)",
            "BLIP-2 Opt 2.7b (LoRA)",
            "Qwen3-VL-2B (LoRA)",
            "Gemma (Google API)",
        ],
        "preprocessing": "enabled",
    }


@app.get("/model/metrics")
async def model_metrics():
    """Return model/parameter counts and device/GPU memory info for all three local models."""

    def _gpu_snapshot(m: torch.nn.Module, label: str) -> dict:
        info: dict = {"label": label}
        try:
            if torch.cuda.is_available():
                dev = next(m.parameters()).device
                dev_idx = dev.index if hasattr(dev, "index") else torch.cuda.current_device()
                info.update({
                    "cuda_available":               True,
                    "cuda_device_index":            int(dev_idx),
                    "cuda_device_name":             torch.cuda.get_device_name(dev_idx),
                    "torch_cuda_memory_allocated":  sizeof_fmt(torch.cuda.memory_allocated(dev_idx)),
                    "torch_cuda_memory_reserved":   sizeof_fmt(torch.cuda.memory_reserved(dev_idx)),
                    "torch_cuda_max_memory_allocated": sizeof_fmt(torch.cuda.max_memory_allocated(dev_idx)),
                })
            else:
                info["cuda_available"] = False
        except Exception as e:
            info["error_checking_cuda"] = str(e)
        return info

    proc    = psutil.Process()
    mem     = proc.memory_info()
    sys_mem = psutil.virtual_memory()

    return {
        # ── SmolVLM ──────────────────────────────────────────────────────────
        "smolvlm": {
            "model_name":   getattr(model, "name_or_path", base_model_id),
            "adapter_path": adapter_path,
            "param_stats":  compute_param_stats(model),
            "gpu_info":     _gpu_snapshot(model, "SmolVLM"),
        },
        # ── BLIP-2 ───────────────────────────────────────────────────────────
        "blip2": {
            "model_name":   getattr(blip_model, "name_or_path", blip_base_model_id),
            "adapter_path": blip_adapter_path,
            "param_stats":  compute_param_stats(blip_model),
            "gpu_info":     _gpu_snapshot(blip_model, "BLIP-2"),
        },
        # ── Qwen3 ─────────────────────────────────────────────────────────────
        "qwen3": {
            "model_name":   getattr(qwen3_model, "name_or_path", qwen3_base_model_id),
            "adapter_path": qwen3_adapter_path,
            "param_stats":  compute_param_stats(qwen3_model),
            "gpu_info":     _gpu_snapshot(qwen_model, "Qwen3-VL-2B"),
        },
        # ── Qwen3.5 ─────────────────────────────────────────────────────────────
        "qwen3.5": {
            "model_name":   getattr(qwen_model, "name_or_path", qwen_base_model_id),
            "adapter_path": qwen_adapter_path,
            "param_stats":  compute_param_stats(qwen_model),
            "gpu_info":     _gpu_snapshot(qwen_model, "Qwen3.5-2B"),
        },
        # -- Gemma (API only - no local model) --
        "gemma": {
            "model_name":   GEMMA_MODEL,
            "backend":      "Google GenAI API",
            "api_key_set":  bool(GOOGLE_API_KEY),
            "client_ready": genai_client is not None,
        },
        # ── Host ─────────────────────────────────────────────────────────────
        "host": {
            "process_rss_bytes":        mem.rss,
            "process_rss_human":        sizeof_fmt(mem.rss),
            "system_total_memory":      sys_mem.total,
            "system_available_memory":  sys_mem.available,
            "system_available_human":   sizeof_fmt(sys_mem.available),
        },
    }


@app.get("/metrics/simple")
async def metrics_simple():
    """Simple runtime metrics summary (rolling gen times, counts)."""
    return {
        "generation": get_generation_stats(),
        "server_time": time.time(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)