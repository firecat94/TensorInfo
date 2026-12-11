import argparse
import base64
import ctypes
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import tkinter as tk
import webbrowser
import zlib
from collections import defaultdict
from pathlib import Path
from tkinter import filedialog, font, ttk

try:
    import winreg
except ImportError:
    winreg = None

APP_VERSION = "1.0.15"
WTFPL_URL = "http://www.wtfpl.net/"
IS_WINDOWS = sys.platform == "win32" and winreg is not None
APP_USER_MODEL_ID = "Firecat.TensorInfo.Desktop"

# Byte sizes for common safetensors dtypes
DTYPE_SIZES = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F8_E5M2": 1, "F8_E4M3": 1, "I8": 1, "U8": 1, "BOOL": 1,
}

LORA_MARKERS = (".lora_A.", ".lora_B.", ".lora_down.", ".lora_up.", ".lora_")

# Prefix mapping to categorize diffusion/LLM/VAE/LoRA/Upscaler architectures
CATEGORY_RULES = [
    # --- Diffusion Backbones (UNet / DiT / MMDiT / Video) ---
    ("model.diffusion_model.", "UNet / Diffusion Backbone (LDM)"),
    ("diffusion_model.", "Diffusion Backbone / LoRA Weights"),
    ("transformer.", "DiT / MMDiT Transformer Backbone"),
    ("model.double_layers.", "MMDiT Double Layers (AuraFlow / DiT)"),
    ("model.single_layers.", "MMDiT Single Layers (AuraFlow / DiT)"),
    ("model.double_blocks.", "Flux / DiT Double Blocks"),
    ("model.single_blocks.", "Flux / DiT Single Blocks"),
    ("model.joint_blocks.", "MMDiT Joint Blocks (SD3 / AuraFlow)"),
    ("model.blocks.", "DiT / Video Transformer Blocks"),
    ("single_stream_blocks.", "DiT Single-Stream Blocks (HiDream)"),
    ("double_stream_blocks.", "DiT Double-Stream Blocks (HiDream)"),
    ("double_stream_modulation_img.", "Modulation / AdaLN Heads"),
    ("double_stream_modulation_txt.", "Modulation / AdaLN Heads"),
    ("single_stream_modulation.", "Modulation / AdaLN Heads"),
    ("transformer_blocks.", "DiT / Transformer Blocks (transformer_blocks.)"),
    ("double_blocks.", "Flux / DiT Double Blocks"),
    ("single_blocks.", "Flux / DiT Single Blocks"),
    ("joint_blocks.", "MMDiT Joint Blocks (SD3 / AuraFlow)"),
    ("blocks.", "DiT / Video Transformer Blocks (Wan / Hunyuan)"),
    ("net.", "Diffusion / Transformer Backbone (net.)"),
    ("down_blocks.", "UNet / Diffusion Backbone (LDM)"),
    ("mid_block.", "UNet / Diffusion Backbone (LDM)"),
    ("up_blocks.", "UNet / Diffusion Backbone (LDM)"),
    ("add_embedding.", "UNet / Diffusion Backbone (LDM)"),
    ("encoder_hid_proj.", "UNet / Diffusion Backbone (LDM)"),
    ("conv_in.", "UNet / Diffusion Backbone (LDM)"),
    ("conv_out.", "UNet / Diffusion Backbone (LDM)"),
    ("conv_norm_out.", "UNet / Diffusion Backbone (LDM)"),
    ("model.noise_refiner.", "Lumina / DiT Noise Refiner"),
    ("model.context_refiner.", "Lumina / DiT Context Refiner"),
    ("noise_refiner.", "Lumina / DiT Noise Refiner"),
    ("context_refiner.", "Lumina / DiT Context Refiner"),
    ("model.x_embedder.", "DiT Patch / Input Embedder"),
    ("model.t_embedder.", "DiT Timestep Embedder"),
    ("model.y_embedder.", "DiT Class / Label Embedder"),
    ("model.cap_embedder.", "DiT Caption Embedder"),
    ("x_embedder.", "DiT Patch / Input Embedder"),
    ("t_embedder.", "DiT Timestep Embedder"),
    ("y_embedder.", "DiT Class / Label Embedder"),
    ("cap_embedder.", "DiT Caption Embedder"),
    ("p_embedder.", "Pool / Prompt Embedder"),
    ("caption_projection.", "Caption Projection"),
    ("distilled_guidance_layer.", "Guidance Distillation Layer"),
    ("model.cond_seq_linear.", "DiT Conditioning Projection"),
    ("model.init_x_linear.", "DiT Patch / Input Projection"),
    ("model.final_linear.", "DiT Final Output Layer"),
    ("model.final_layer.", "DiT Final Output Layer"),
    ("model.modF.", "DiT Final Modulation Head"),
    ("model.register_tokens", "DiT Register Tokens"),
    ("text_embedder.", "Text Embedder"),
    ("time_embedding.", "Time / Conditioning Embedding"),
    ("time_text_embed.", "Time / Text Conditioning Embedder"),
    ("time_in.", "Flux / DiT Timestep Embedding"),
    ("vector_in.", "Flux / DiT Vector Conditioning"),
    ("txt_in.", "Flux / DiT Text Projection"),
    ("img_in.", "Flux / DiT Image Latent Projection"),
    ("guidance_in.", "Flux Guidance Distillation Embedding"),
    ("final_layer.", "DiT Final Output Layer"),
    ("norm_out.", "Final Output Norm"),
    ("proj_out.", "Final Output Projection"),
    ("txt_norm.", "Text Conditioning Norm"),
    ("txtfusion.", "Text Fusion Module"),
    ("tproj.", "Timestep / Conditioning Projection"),
    ("txtmlp.", "Text MLP Projection"),
    ("tmlp.", "Timestep MLP Projection"),
    ("shared_block_modulation.", "Modulation / AdaLN Heads"),
    ("video_head_modulation.", "Modulation / AdaLN Heads"),
    ("video_embedder.", "Video / Patch Projection & Norm"),
    ("final_linear_video.", "Video / Patch Projection & Norm"),
    ("final_norm_video.", "Video / Patch Projection & Norm"),
    ("rope.", "RoPE Positional Embeddings"),
    ("stage_1.", "Cascaded Diffusion Stage 1"),
    ("stage_2.", "Cascaded Diffusion Stage 2"),
    ("diffusion_head.", "Multimodal Diffusion Head"),
    ("visual_decoder.", "Multimodal Visual Token Decoder"),

    # --- Diffusion Noise Schedules ---
    ("betas", "Diffusion Noise Schedule Buffers (1,000 Steps)"),
    ("alphas", "Diffusion Noise Schedule Buffers (1,000 Steps)"),
    ("sqrt", "Diffusion Noise Schedule Buffers (1,000 Steps)"),
    ("posterior", "Diffusion Noise Schedule Buffers (1,000 Steps)"),
    ("log", "Diffusion Noise Schedule Buffers (1,000 Steps)"),

    # --- ControlNets & T2I-Adapters ---
    ("control_model.", "ControlNet (LDM / SD1.5 / SDXL)"),
    ("controlnet.", "ControlNet"),
    ("controlnet_", "ControlNet / Flux ControlNet"),
    ("input_hint_block.", "ControlNet Hint Conditioning Block"),
    ("zero_convs.", "ControlNet Zero Convolutions"),
    ("middle_block_out.", "ControlNet Middle Block Output"),
    ("adapter.", "T2I-Adapter"),
    ("body.", "T2I-Adapter / Upscaler Residual Body"),

    # --- IP-Adapters & Vision Conditioning ---
    ("image_proj.", "IP-Adapter Image Projection"),
    ("ip_adapter.", "IP-Adapter Attention Layers"),
    ("vision_model.", "CLIP Vision / SigLIP Encoder"),
    ("visual.", "Vision Encoder / Multimodal Visual Tower"),

    # --- AnimateDiff & Motion Modules ---
    ("motion_modules.", "AnimateDiff Motion Module"),
    ("temporal_transformer.", "Video Temporal Transformer"),
    ("temporal_attention.", "Video Temporal Attention"),

    # --- LoRA / LyCORIS / DoRA / Embeddings ---
    ("lora_unet_", "LoRA (UNet / Backbone)"),
    ("lora_transformer_", "LoRA (DiT / Transformer Backbone)"),
    ("lora_te1_", "LoRA (Text Encoder 1)"),
    ("lora_te2_", "LoRA (Text Encoder 2)"),
    ("lora_te3_", "LoRA (Text Encoder 3)"),
    ("lora_te_", "LoRA (Text Encoder)"),
    ("lycoris_", "LyCORIS Adapter (LoHa / LoKr / OFT)"),
    ("hada_", "LyCORIS LoHa Weights"),
    ("lokr_", "LyCORIS LoKr Weights"),
    ("oft_", "LyCORIS OFT Weights"),
    ("dora_scale", "DoRA Magnitude Scale"),
    ("string_to_param.", "Textual Inversion (Embedding)"),
    ("emb_params", "Textual Inversion (Embedding)"),

    # --- VAEs (Variational Autoencoders) ---
    ("first_stage_model.", "VAE (Autoencoder)"),
    ("vae.", "VAE (Autoencoder)"),
    ("decoder.", "VAE (Autoencoder)"),
    ("encoder.", "VAE (Autoencoder)"),
    ("bn.", "VAE (Autoencoder)"),
    ("conv1.", "VAE (Autoencoder)"),
    ("conv2.", "VAE (Autoencoder)"),
    ("quant_conv.", "VAE Pre-Quantization Conv (Encoder -> Latent)"),
    ("post_quant_conv.", "VAE Post-Quantization Conv (Latent -> Decoder)"),
    ("model_ema.", "VAE EMA / Training State (Unused in Inference)"),

    # --- Text Encoders & LLMs ---
    ("conditioner.embedders.0.", "CLIP-L Text Encoder"),
    ("conditioner.embedders.1.", "OpenCLIP-G Text Encoder"),
    ("conditioner.embedders.2.", "T5-XXL Text Encoder"),
    ("cond_stage_model.", "CLIP Text Encoder"),
    ("text_encoders.clip_l.", "CLIP-L Text Encoder"),
    ("text_encoders.clip_g.", "OpenCLIP-G Text Encoder"),
    ("text_encoders.t5xxl.", "T5-XXL Text Encoder"),
    ("text_encoders.llama.", "Llama Text Encoder"),
    ("text_encoders.gemma.", "Gemma Text Encoder"),
    ("text_encoders.", "Text Encoder"),
    ("text_encoder.", "Text Encoder 1"),
    ("text_encoder_2.", "Text Encoder 2"),
    ("text_encoder_3.", "Text Encoder 3"),
    ("encoder.block.", "T5 Encoder Transformer Blocks"),
    ("shared.", "T5 Shared Token Embeddings"),
    ("model.layers.", "LLM / Transformer Layers (Llama / Qwen / Gemma)"),
    ("model.embed_tokens.", "LLM Token Embeddings"),
    ("model.", "LLM / Transformer Backbone (model.)"),
    ("lm_head.", "Language Model Head (lm_head.)"),

    # --- Upscalers & Super-Resolution (ESRGAN, SwinIR, DAT, SPAN, HAT, etc.) ---
    ("model.0.", "ESRGAN / RRDBNet Input Conv"),
    ("model.1.sub.", "ESRGAN / RRDBNet Residual-in-Residual Blocks"),
    ("groups.", "Upscaler Residual / Attention Groups"),
    ("block_1.", "Upscaler Attention / Conv Blocks"),
    ("block_2.", "Upscaler Attention / Conv Blocks"),
    ("block_3.", "Upscaler Attention / Conv Blocks"),
    ("block_4.", "Upscaler Attention / Conv Blocks"),
    ("block_5.", "Upscaler Attention / Conv Blocks"),
    ("block_6.", "Upscaler Attention / Conv Blocks"),
    ("conv_first.", "Upscaler Feature Extraction (Head)"),
    ("patch_embed.", "Upscaler Patch Embedding"),
    ("conv_1.", "Upscaler Feature / Conv Blocks"),
    ("conv_2.", "Upscaler Feature / Conv Blocks"),
    ("conv_cat.", "Upscaler Feature Fusion / Concat"),
    ("before_RG.", "Upscaler Residual Group Pre-Conv"),
    ("conv_before_upsample.", "Upscaler Pre-Upsample Conv"),
    ("conv_after_body.", "Upscaler Body Post-Conv"),
    ("conv_body.", "Upscaler Body Post-Conv"),
    ("conv_up1.", "Upscaler Reconstruction / PixelShuffle"),
    ("conv_up2.", "Upscaler Reconstruction / PixelShuffle"),
    ("conv_hr.", "Upscaler High-Res Refinement Conv"),
    ("conv_after.", "Upscaler Output Projection (Tail)"),
    ("conv_last.", "Upscaler Output Projection (Tail)"),
    ("upsampler.", "Upscaler Reconstruction / PixelShuffle"),
    ("upsample.", "Upscaler Reconstruction / PixelShuffle"),
    ("relative_position_index_OCA", "HAT Overlapping Cross-Attention Index"),
    ("relative_position_index_SA", "Upscaler Self-Attention Position Index"),
    ("relative_", "Upscaler Relative Position Bias / Tables"),
    ("relative.", "Upscaler Relative Position Bias / Tables"),
    ("norm.", "Upscaler Output / Layer Normalization"),
    ("layers.", "DiT / Transformer Layers"),

    # --- Face Restoration & Vision Utilities (GFPGAN, CodeFormer, SAM, Depth) ---
    ("stylegan_decoder.", "GFPGAN Face Restoration Decoder"),
    ("codebook.", "CodeFormer VQGAN Codebook"),
    ("image_encoder.", "SAM / Vision Image Encoder"),
    ("mask_decoder.", "SAM Mask Decoder"),
    ("prompt_encoder.", "SAM Prompt Encoder"),
    ("pretrained.", "DepthAnything / MiDaS Backbone"),
    ("depth_head.", "Depth Estimation Head"),
]

_SORTED_CATEGORY_RULES = sorted(CATEGORY_RULES, key=lambda item: len(item[0]), reverse=True)

BACKBONE_CATEGORIES = {
    "UNet / Diffusion Backbone (LDM)",
    "Diffusion Backbone / LoRA Weights",
    "DiT / MMDiT Transformer Backbone",
    "MMDiT Single Layers (AuraFlow / DiT)",
    "MMDiT Double Layers (AuraFlow / DiT)",
    "DiT Single-Stream Blocks (HiDream)",
    "DiT Double-Stream Blocks (HiDream)",
    "DiT / Transformer Blocks (transformer_blocks.)",
    "Flux / DiT Double Blocks",
    "Diffusion / Transformer Backbone (net.)",
    "DiT / Video Transformer Blocks (Wan / Hunyuan)",
    "DiT / Transformer Layers",
    "Cascaded Diffusion Stage 1",
    "Cascaded Diffusion Stage 2",
}

TEXT_ENCODER_CATEGORIES = {
    "Text Encoder",
    "CLIP Text Encoder",
    "CLIP-L Text Encoder",
    "OpenCLIP-G Text Encoder",
    "T5-XXL Text Encoder",
    "Llama Text Encoder",
    "Gemma Text Encoder",
    "Text Encoder 1",
    "Text Encoder 2",
    "Text Encoder 3",
    "T5 Encoder Transformer Blocks",
    "T5 Shared Token Embeddings",
    "Text Embedder",
}

LLM_CATEGORIES = {
    "LLM / Transformer Backbone (model.)",
    "LLM / Transformer Layers (Llama / Qwen / Gemma)",
    "LLM Token Embeddings",
    "Language Model Head (lm_head.)",
}

UPSCALER_CATEGORIES = {
    "ESRGAN / RRDBNet Input Conv",
    "ESRGAN / RRDBNet Residual-in-Residual Blocks",
    "Upscaler Residual / Attention Groups",
    "Upscaler Attention / Conv Blocks",
    "Upscaler Feature Extraction (Head)",
    "Upscaler Patch Embedding",
    "Upscaler Feature / Conv Blocks",
    "Upscaler Feature Fusion / Concat",
    "Upscaler Residual Group Pre-Conv",
    "Upscaler Pre-Upsample Conv",
    "Upscaler Body Post-Conv",
    "Upscaler High-Res Refinement Conv",
    "Upscaler Output Projection (Tail)",
    "Upscaler Reconstruction / PixelShuffle",
    "HAT Overlapping Cross-Attention Index",
    "Upscaler Self-Attention Position Index",
    "Upscaler Relative Position Bias / Tables",
    "Upscaler Output / Layer Normalization",
    "HAT Hybrid Attention Group (RHAG)",
    "HAT Overlapping Cross-Attention (OCAB)",
    "HAT Channel Attention Block (CAB)",
}

UPSCALER_STRUCTURAL_MARKERS = {
    "ESRGAN / RRDBNet Input Conv",
    "ESRGAN / RRDBNet Residual-in-Residual Blocks",
    "Upscaler Residual / Attention Groups",
    "Upscaler Attention / Conv Blocks",
    "Upscaler Residual Group Pre-Conv",
    "Upscaler Pre-Upsample Conv",
    "Upscaler High-Res Refinement Conv",
    "Upscaler Reconstruction / PixelShuffle",
    "HAT Overlapping Cross-Attention Index",
    "Upscaler Self-Attention Position Index",
    "Upscaler Relative Position Bias / Tables",
    "HAT Hybrid Attention Group (RHAG)",
    "HAT Overlapping Cross-Attention (OCAB)",
    "HAT Channel Attention Block (CAB)",
}

CONTROL_ADAPTER_CATEGORIES = {
    "ControlNet (LDM / SD1.5 / SDXL)",
    "ControlNet",
    "ControlNet / Flux ControlNet",
    "ControlNet Hint Conditioning Block",
    "ControlNet Zero Convolutions",
    "ControlNet Middle Block Output",
    "T2I-Adapter",
    "T2I-Adapter / Upscaler Residual Body",
}

VISION_UTILITY_CATEGORIES = {
    "GFPGAN Face Restoration Decoder",
    "CodeFormer VQGAN Codebook",
    "SAM / Vision Image Encoder",
    "SAM Mask Decoder",
    "SAM Prompt Encoder",
    "DepthAnything / MiDaS Backbone",
    "Depth Estimation Head",
}

SCROLLBAR_MODES = (
    "always",
    "movement",
    "never",
)

SCROLLBAR_TIMEOUT_MS = 3000

DEFAULT_SETTINGS = {
    "font_family": "Consolas",
    "font_size": 10,
    "scrollbar_mode": "movement",
    "word_wrap": False,
    "show_all_tensors": True,
    "window_x": None,
    "window_y": None,
    "window_width": 1020,
    "window_height": 740,
    "window_state": "normal",
}

DARK_PALETTE = {
    "bg": "#1e1e1e",
    "surface": "#252526",
    "control": "#333333",
    "control_hover": "#454545",
    "fg": "#d4d4d4",
    "muted": "#9cdcfe",
    "link": "#4ea8de",
    "border": "#3c3c3c",
    "select_bg": "#264f78",
    "scroll_trough": "#1e1e1e",
    "scroll_thumb": "#4a4a4a",
    "scroll_thumb_hover": "#686868",
}

LIGHT_PALETTE = {
    "bg": "#ffffff",
    "surface": "#f3f3f3",
    "control": "#e5e5e5",
    "control_hover": "#d4d4d4",
    "fg": "#1e1e1e",
    "muted": "#005a9e",
    "link": "#0066cc",
    "border": "#cccccc",
    "select_bg": "#add6ff",
    "scroll_trough": "#f3f3f3",
    "scroll_thumb": "#c1c1c1",
    "scroll_thumb_hover": "#a0a0a0",
}

SHELL_REG_KEY = r"Software\Classes\SystemFileAssociations\.safetensors\shell\TensorInfo"


def _hex_rgb(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _lerp_rgb(c1, c2, t):
    t = _clamp01(t)
    return tuple(c1[i] + (c2[i] - c1[i]) * t for i in range(3))


def _grad_3stop(c0, c1, c2, t):
    return _lerp_rgb(c0, c1, t * 2.0) if t <= 0.5 else _lerp_rgb(c1, c2, (t - 0.5) * 2.0)


def _dist_seg(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    u = _clamp01(((px - ax) * vx + (py - ay) * vy) / denom) if denom else 0.0
    return math.hypot(px - (ax + u * vx), py - (ay + u * vy))


def _cubic_bezier(p0, p1, p2, p3, steps=24):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        a, b, c, d = mt**3, 3 * mt**2 * t, 3 * mt * t**2, t**3
        pts.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return pts


def _point_in_poly(px, py, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / ((y2 - y1) or 1e-9) + x1):
            inside = not inside
    return inside


def _dist_poly_edge(px, py, poly):
    n = len(poly)
    return min(_dist_seg(px, py, poly[i][0], poly[i][1], poly[(i + 1) % n][0], poly[(i + 1) % n][1]) for i in range(n))


def _dist_round_rect(px, py, rx, ry, rw, rh, radius):
    cx = max(rx + radius, min(rx + rw - radius, px))
    cy = max(ry + radius, min(ry + rh - radius, py))
    return math.hypot(px - cx, py - cy) - radius


def _composite_over(dst, sr, sg, sb, sa):
    if sa <= 0.0:
        return dst
    dr, dg, db, da = dst
    out_a = sa + da * (1.0 - sa)
    if out_a <= 1e-9:
        return (0.0, 0.0, 0.0, 0.0)
    k = da * (1.0 - sa)
    return (
        (sr * sa + dr * k) / out_a,
        (sg * sa + dg * k) / out_a,
        (sb * sa + db * k) / out_a,
        out_a,
    )


def _render_icon_rgba(size, supersample=False):
    scale = 2 if (supersample and size <= 64) else 1
    w = h = size * scale
    s = w / 256.0
    b_steps = 24 if size >= 32 else 12
    h_steps = max(8, b_steps // 2)

    c_or0, c_or1, c_or2 = _hex_rgb("#FFB703"), _hex_rgb("#FB8500"), _hex_rgb("#E63946")
    c_bl0, c_bl1, c_bl2 = _hex_rgb("#00B4D8"), _hex_rgb("#0077B6"), _hex_rgb("#1D3557")
    c_shd = _hex_rgb("#0A192F")

    diamonds = [
        [(108 * s, 102 * s), (184 * s, 146 * s), (108 * s, 190 * s), (32 * s, 146 * s)],
        [(108 * s, 38 * s), (184 * s, 82 * s), (108 * s, 126 * s), (32 * s, 82 * s)],
    ]
    bubble_poly = (
        _cubic_bezier((182 * s, 128 * s), (211.823 * s, 128 * s), (236 * s, 150.386 * s), (236 * s, 178 * s), b_steps)
        + _cubic_bezier((236 * s, 178 * s), (236 * s, 205.614 * s), (211.823 * s, 228 * s), (182 * s, 228 * s), b_steps)
        + _cubic_bezier((182 * s, 228 * s), (172.64 * s, 228 * s), (163.84 * s, 225.79 * s), (156.18 * s, 221.91 * s), h_steps)
        + [(134 * s, 230 * s), (141.65 * s, 209.42 * s)]
        + _cubic_bezier((141.65 * s, 209.42 * s), (133.15 * s, 200.78 * s), (128 * s, 189.91 * s), (128 * s, 178 * s), h_steps)
        + _cubic_bezier((128 * s, 178 * s), (128 * s, 150.386 * s), (152.177 * s, 128 * s), (182 * s, 128 * s), b_steps)
    )

    half_stroke, aa = 7.5 * s, 1.0
    blur_r, b_stroke_r = max(1.0, 6.0 * s), 3.0 * s
    buf = [[(0.0, 0.0, 0.0, 0.0)] * w for _ in range(h)]

    for y in range(h):
        py = y + 0.5
        for x in range(w):
            px = x + 0.5
            col = buf[y][x]

            for poly in diamonds:
                gr, gg, gb = _grad_3stop(c_or0, c_or1, c_or2, _clamp01(((px - 28 * s) + (py - 24 * s)) / (320 * s)))
                if _point_in_poly(px, py, poly):
                    col = _composite_over(col, gr, gg, gb, 0.12)
                stroke_cov = _clamp01(half_stroke + 0.5 * aa - _dist_poly_edge(px, py, poly))
                if stroke_cov > 0.0:
                    col = _composite_over(col, gr, gg, gb, stroke_cov)

            sh_ed = _dist_poly_edge(px, py - 4 * s, bubble_poly)
            sh_a = 0.28 if _point_in_poly(px, py - 4 * s, bubble_poly) else 0.28 * (max(0.0, 1.0 - sh_ed / blur_r) ** 1.6)
            if sh_a > 0.002:
                col = _composite_over(col, c_shd[0], c_shd[1], c_shd[2], sh_a)

            b_in, b_ed = _point_in_poly(px, py, bubble_poly), _dist_poly_edge(px, py, bubble_poly)
            w_edge = b_stroke_r + 0.5 * aa
            if b_in or b_ed <= w_edge:
                if b_in:
                    br, bg_c, bb = _grad_3stop(c_bl0, c_bl1, c_bl2, _clamp01(((px - 128 * s) + (py - 128 * s)) / (216 * s)))
                    col = _composite_over(col, br, bg_c, bb, 1.0)
                if b_ed <= w_edge:
                    col = _composite_over(col, 255.0, 255.0, 255.0, _clamp01(w_edge - b_ed))

            glyph_d = min(
                math.hypot(px - 182 * s, py - 157 * s) - 6.5 * s,
                _dist_round_rect(px, py, 176 * s, 171 * s, 12 * s, 31 * s, 6.0 * s),
            )
            g_cov = _clamp01(0.5 * aa - glyph_d)
            if g_cov > 0.0:
                col = _composite_over(col, 255.0, 255.0, 255.0, g_cov)

            buf[y][x] = col

    out = bytearray(size * size * 4)
    idx = 0
    for y in range(size):
        for x in range(size):
            if scale == 1:
                r, g, b, a = buf[y][x]
                a *= 255.0
            else:
                cells = (buf[y * 2][x * 2], buf[y * 2][x * 2 + 1], buf[y * 2 + 1][x * 2], buf[y * 2 + 1][x * 2 + 1])
                r = sum(c[0] for c in cells) * 0.25
                g = sum(c[1] for c in cells) * 0.25
                b = sum(c[2] for c in cells) * 0.25
                a = sum(c[3] for c in cells) * 63.75
            out[idx:idx + 4] = bytes(max(0, min(255, int(round(v)))) for v in (r, g, b, a))
            idx += 4
    return bytes(out)


def _encode_png_rgba(width, height, rgba_bytes):
    def _chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    stride = width * 4
    raw = b"".join(b"\x00" + rgba_bytes[y * stride:(y + 1) * stride] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level=6)) + _chunk(b"IEND", b"")


def build_tk_16x16_photo(root):
    png_data = _encode_png_rgba(16, 16, _render_icon_rgba(16, supersample=False))
    return tk.PhotoImage(master=root, data=base64.b64encode(png_data).decode("ascii"))


def write_ico_file(ico_path):
    if not ico_path:
        return None
    entries = [(sz, _encode_png_rgba(sz, sz, _render_icon_rgba(sz, supersample=(sz <= 48)))) for sz in (256, 48, 32, 16)]
    header = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    dir_buf, blob_buf = bytearray(), bytearray()
    for sz, png_data in entries:
        dim = 0 if sz >= 256 else sz
        dir_buf.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_data), offset))
        blob_buf.extend(png_data)
        offset += len(png_data)
    target = Path(ico_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(header + bytes(dir_buf) + bytes(blob_buf))
    return target


def set_windows_app_user_model_id(app_id=APP_USER_MODEL_ID):
    if IS_WINDOWS:
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(str(app_id))
        except Exception:
            pass


def ensure_appdata_ico_file():
    if not IS_WINDOWS:
        return None
    ico = appdata_ico_path()
    if ico and not ico.is_file():
        try:
            return write_ico_file(ico)
        except OSError:
            return None
    return ico if (ico and ico.is_file()) else None


def apply_windows_app_icon(window, ico_path):
    if not IS_WINDOWS or not ico_path:
        return
    ico_file = Path(ico_path)
    if not ico_file.is_file():
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id()) or window.winfo_id()
        if not hwnd:
            return
        path_str = str(ico_file.resolve())
        for icon_type, sz in ((1, 0), (0, 16)):  # IMAGE_ICON, ICON_BIG / ICON_SMALL
            hicon = ctypes.windll.user32.LoadImageW(None, path_str, 1, sz, sz, 0x00000010)
            if hicon:
                ctypes.windll.user32.SendMessageW(hwnd, 0x0080, icon_type, hicon)
    except Exception:
        pass


def hide_attached_console():
    if not IS_WINDOWS:
        return
    try:
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 0)
        ctypes.windll.kernel32.FreeConsole()
    except Exception:
        pass


def parse_version_tuple(ver_str):
    parts = [int(n) for n in re.findall(r"\d+", str(ver_str or "0"))]
    return tuple(parts) if parts else (0,)


def read_script_version(script_path):
    try:
        text = Path(script_path).read_text(encoding="utf-8", errors="ignore")
        match = re.search(r'^\s*APP_VERSION\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
        if match:
            return match.group(1).strip()
    except OSError:
        pass
    return "0.0.0"


def appdata_dir():
    if IS_WINDOWS:
        return Path.home() / "AppData" / "Roaming" / "TensorInfo"
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_config) if xdg_config else (Path.home() / ".config")
    return base / "TensorInfo"


def appdata_script_path():
    return appdata_dir() / "TensorInfo.py"


def appdata_ico_path():
    if not IS_WINDOWS:
        return None
    return appdata_dir() / "TensorInfo.ico"


def appdata_settings_path():
    return appdata_dir() / "tensorinfo_settings.json"


def local_settings_path():
    return Path(__file__).resolve().with_name("tensorinfo_settings.json")


def start_menu_shortcut_dir():
    base = Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    return base / "TensorInfo"


def is_running_from_appdata():
    if not IS_WINDOWS:
        return False
    try:
        return Path(__file__).resolve() == appdata_script_path().resolve()
    except OSError:
        return False


def is_installed_to_appdata():
    if not IS_WINDOWS:
        return False
    return appdata_script_path().is_file()


def get_python_gui_exe():
    python_exe = Path(sys.executable)
    if IS_WINDOWS:
        pythonw = python_exe.with_name("pythonw.exe")
        return str(pythonw if pythonw.exists() else python_exe)
    return str(python_exe)


def create_start_menu_shortcut(target_script, ico_file=None):
    if not IS_WINDOWS:
        return
    shortcut_dir = start_menu_shortcut_dir()
    shortcut_dir.mkdir(parents=True, exist_ok=True)
    lnk_path = shortcut_dir / "TensorInfo.lnk"
    exe = get_python_gui_exe()
    args = f'"{Path(target_script).resolve()}"'
    work_dir = str(Path(target_script).resolve().parent)
    icon_loc = str(Path(ico_file).resolve()) if ico_file and Path(ico_file).is_file() else "shell32.dll,23"

    ps_script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut('{str(lnk_path).replace(chr(39), chr(39)*2)}'); "
        f"$sc.TargetPath = '{exe.replace(chr(39), chr(39)*2)}'; "
        f"$sc.Arguments = '{args.replace(chr(39), chr(39)*2)}'; "
        f"$sc.WorkingDirectory = '{work_dir.replace(chr(39), chr(39)*2)}'; "
        f"$sc.IconLocation = '{icon_loc.replace(chr(39), chr(39)*2)}'; "
        "$sc.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def remove_start_menu_shortcut():
    if not IS_WINDOWS:
        return
    shortcut_dir = start_menu_shortcut_dir()
    if shortcut_dir.exists():
        shutil.rmtree(shortcut_dir, ignore_errors=True)


def launch_script_detached(script_path, extra_args=None):
    exe = get_python_gui_exe()
    args = ["--no-handoff", *(extra_args or [])]
    cmd = [exe, str(Path(script_path).resolve()), *args]
    if IS_WINDOWS:
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0  # SW_HIDE
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        try:
            subprocess.Popen(cmd, startupinfo=si, creationflags=creationflags, close_fds=True)
            return True
        except OSError:
            return False
    try:
        subprocess.Popen(cmd, close_fds=True, start_new_session=True)
        return True
    except OSError:
        return False


def maybe_hand_off_to_appdata(forwarded_args):
    if not IS_WINDOWS or is_running_from_appdata():
        return False
    installed_script = appdata_script_path()
    if not installed_script.is_file():
        return False

    installed_ver = parse_version_tuple(read_script_version(installed_script))
    current_ver = parse_version_tuple(APP_VERSION)
    if current_ver > installed_ver:
        try:
            installed_script.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(__file__).resolve(), installed_script)
            dest_ico = write_ico_file(appdata_ico_path())
            create_start_menu_shortcut(installed_script, dest_ico)
        except OSError:
            pass

    return launch_script_detached(installed_script, forwarded_args)


def is_filetype_registered():
    if not IS_WINDOWS:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, SHELL_REG_KEY + r"\command", 0, winreg.KEY_READ):
            return True
    except OSError:
        return False


def register_filetype(target_script=None, ico_file=None):
    if not IS_WINDOWS:
        return
    script = str(Path(target_script or __file__).resolve())
    exe = get_python_gui_exe()
    cmd = f'"{exe}" "{script}" "%1"'
    icon_val = str(Path(ico_file).resolve()) if ico_file and Path(ico_file).is_file() else "shell32.dll,23"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, SHELL_REG_KEY) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, "Inspect with TensorInfo")
        winreg.SetValueEx(key, "Icon", 0, winreg.REG_SZ, icon_val)
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, SHELL_REG_KEY + r"\command") as cmd_key:
        winreg.SetValueEx(cmd_key, "", 0, winreg.REG_SZ, cmd)


def unregister_filetype():
    if not IS_WINDOWS:
        return
    for sub in (SHELL_REG_KEY + r"\command", SHELL_REG_KEY):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
        except OSError:
            pass


def _handle_remove_readonly(func, path, _exc_info):
    try:
        os.chmod(path, 0o700)
        func(path)
    except OSError:
        pass


def install_to_appdata(current_settings):
    dest_dir = appdata_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_script = dest_dir / "TensorInfo.py"
    shutil.copy2(Path(__file__).resolve(), dest_script)
    dest_ico = write_ico_file(appdata_ico_path()) if IS_WINDOWS else None

    dest_settings = dest_dir / "tensorinfo_settings.json"
    if local_settings_path().is_file():
        shutil.copy2(local_settings_path(), dest_settings)
    else:
        dest_settings.write_text(json.dumps(current_settings, indent=2), encoding="utf-8")

    if IS_WINDOWS:
        create_start_menu_shortcut(dest_script, dest_ico)
        if is_filetype_registered():
            register_filetype(dest_script, dest_ico)
    return dest_script


def _try_remove_dir(target_dir, attempts=3):
    for attempt in range(attempts):
        try:
            shutil.rmtree(target_dir, onerror=_handle_remove_readonly)
            if not target_dir.exists():
                return True
        except OSError:
            pass
        if attempt + 1 < attempts:
            time.sleep(0.08 * (attempt + 1))
    return not target_dir.exists()


def _restart_explorer_shell():
    if not IS_WINDOWS:
        return False
    try:
        subprocess.run(
            ["taskkill", "/f", "/im", "explorer.exe"],
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.35)
        subprocess.Popen(
            ["explorer.exe"],
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
            close_fds=True,
        )
        time.sleep(0.75)
        return True
    except OSError:
        return False


def _prompt_restart_explorer(parent_window=None):
    owns_root = parent_window is None
    if owns_root:
        root = tk.Tk()
        root.withdraw()
        set_windows_app_user_model_id()
        dark = is_windows_dark_mode()
        palette = configure_ttk_theme(root, dark)
        icon_photo = None
        try:
            icon_photo = build_tk_16x16_photo(root)
            root.iconphoto(False, icon_photo)
        except Exception:
            pass
    else:
        root = parent_window
        dark = is_windows_dark_mode()
        palette = DARK_PALETTE if dark else LIGHT_PALETTE
        icon_photo = None

    dlg = ConfirmDialog(
        root,
        title="Finish TensorInfo Uninstall",
        heading="Windows Explorer is locking the AppData folder",
        body=(
            "Explorer's icon or thumbnail cache still has an open handle on:\n"
            f"{appdata_dir().resolve()}\n\n"
            "Restart explorer.exe now so the remaining files can be deleted?"
        ),
        confirm_text="Restart Explorer",
        cancel_text="Skip",
        palette=palette,
        dark=dark,
        icon_photo=icon_photo,
    )
    root.wait_window(dlg)
    result = dlg.result
    if owns_root:
        root.destroy()
    return result


def prepare_uninstall_shell():
    if IS_WINDOWS:
        if is_filetype_registered():
            unregister_filetype()
        remove_start_menu_shortcut()


def spawn_detached_cleanup_worker():
    # Copy current script to %TEMP% so the AppData copy can exit and be deleted cleanly
    import tempfile
    temp_worker = Path(tempfile.gettempdir()) / f"tensorinfo_cleanup_{os.getpid()}.py"
    try:
        shutil.copy2(Path(__file__).resolve(), temp_worker)
        launch_script_detached(temp_worker, ["--cleanup-appdata"])
        return True
    except OSError:
        return False


def run_appdata_cleanup_worker():
    dest_dir = appdata_dir()
    if dest_dir.exists() and not _try_remove_dir(dest_dir, attempts=5):
        if IS_WINDOWS and _prompt_restart_explorer(None):
            _restart_explorer_shell()
            _try_remove_dir(dest_dir, attempts=5)
    try:
        Path(__file__).resolve().unlink(missing_ok=True)
    except OSError:
        pass


def uninstall_from_appdata(parent_window=None):
    prepare_uninstall_shell()
    dest_dir = appdata_dir()
    if not dest_dir.exists():
        return True

    if _try_remove_dir(dest_dir, attempts=2):
        return True

    if IS_WINDOWS and dest_dir.exists():
        if _prompt_restart_explorer(parent_window=parent_window):
            _restart_explorer_shell()
            _try_remove_dir(dest_dir, attempts=4)

    return not dest_dir.exists()


def is_windows_dark_mode():
    if not IS_WINDOWS:
        return False
    try:
        key_path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return int(val) == 0
    except OSError:
        return False


def apply_windows_titlebar_theme(window, dark):
    if not IS_WINDOWS:
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id()) or window.winfo_id()
        val = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):
            res = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)
            )
            if res == 0:
                break
    except Exception:
        pass


def configure_ttk_theme(root, dark):
    palette = DARK_PALETTE if dark else LIGHT_PALETTE
    style = ttk.Style(root)
    style.theme_use("clam")

    root.configure(bg=palette["bg"])
    style.configure(
        ".",
        background=palette["surface"],
        foreground=palette["fg"],
        bordercolor=palette["border"],
        darkcolor=palette["surface"],
        lightcolor=palette["surface"],
    )
    style.configure("TFrame", background=palette["surface"])
    style.configure("TLabelframe", background=palette["surface"], foreground=palette["fg"], bordercolor=palette["border"])
    style.configure("TLabelframe.Label", background=palette["surface"], foreground=palette["muted"])
    style.configure("TLabel", background=palette["surface"], foreground=palette["fg"])
    style.configure("Muted.TLabel", background=palette["surface"], foreground=palette["muted"])
    style.configure("Link.TLabel", background=palette["surface"], foreground=palette["link"])
    style.configure("TCheckbutton", background=palette["surface"], foreground=palette["fg"])
    style.map("TCheckbutton", background=[("active", palette["surface"])])

    style.configure(
        "TButton",
        background=palette["control"],
        foreground=palette["fg"],
        bordercolor=palette["border"],
        focusthickness=0,
        padding=(10, 4),
    )
    style.map(
        "TButton",
        background=[("active", palette["control_hover"]), ("pressed", palette["control_hover"])],
    )

    style.configure(
        "TCombobox",
        fieldbackground=palette["control"],
        background=palette["control"],
        foreground=palette["fg"],
        arrowcolor=palette["fg"],
        bordercolor=palette["border"],
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", palette["control"])],
        foreground=[("readonly", palette["fg"])],
    )

    style.configure(
        "TSpinbox",
        fieldbackground=palette["control"],
        background=palette["control"],
        foreground=palette["fg"],
        arrowcolor=palette["fg"],
        bordercolor=palette["border"],
    )

    style.configure(
        "Vertical.TScrollbar",
        troughcolor=palette["scroll_trough"],
        background=palette["scroll_thumb"],
        bordercolor=palette["scroll_trough"],
        arrowcolor=palette["fg"],
        relief="flat",
    )
    style.map(
        "Vertical.TScrollbar",
        background=[("active", palette["scroll_thumb_hover"])],
    )

    style.configure(
        "Horizontal.TScrollbar",
        troughcolor=palette["scroll_trough"],
        background=palette["scroll_thumb"],
        bordercolor=palette["scroll_trough"],
        arrowcolor=palette["fg"],
        relief="flat",
    )
    style.map(
        "Horizontal.TScrollbar",
        background=[("active", palette["scroll_thumb_hover"])],
    )

    apply_windows_titlebar_theme(root, dark)
    return palette


def normalize_scrollbar_mode(mode):
    if mode in SCROLLBAR_MODES:
        return mode
    if mode in ("on scroll", "on mouse movement"):
        return "movement"
    return DEFAULT_SETTINGS["scrollbar_mode"]


def resolve_settings_read_path():
    ad_path = appdata_settings_path()
    if ad_path.is_file():
        return ad_path
    return local_settings_path()


def resolve_settings_write_path():
    if is_running_from_appdata() or is_installed_to_appdata():
        appdata_dir().mkdir(parents=True, exist_ok=True)
        return appdata_settings_path()
    return local_settings_path()


def load_settings():
    path = resolve_settings_read_path()
    data = dict(DEFAULT_SETTINGS)
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                if isinstance(saved.get("font_family"), str) and saved["font_family"].strip():
                    data["font_family"] = saved["font_family"].strip()
                if isinstance(saved.get("font_size"), int) and 6 <= saved["font_size"] <= 36:
                    data["font_size"] = saved["font_size"]
                if "scrollbar_mode" in saved:
                    data["scrollbar_mode"] = normalize_scrollbar_mode(saved["scrollbar_mode"])
                if isinstance(saved.get("word_wrap"), bool):
                    data["word_wrap"] = saved["word_wrap"]
                if isinstance(saved.get("show_all_tensors"), bool):
                    data["show_all_tensors"] = saved["show_all_tensors"]
                if isinstance(saved.get("window_x"), int):
                    data["window_x"] = saved["window_x"]
                if isinstance(saved.get("window_y"), int):
                    data["window_y"] = saved["window_y"]
                if isinstance(saved.get("window_width"), int) and saved["window_width"] >= 200:
                    data["window_width"] = saved["window_width"]
                if isinstance(saved.get("window_height"), int) and saved["window_height"] >= 150:
                    data["window_height"] = saved["window_height"]
                if saved.get("window_state") in ("normal", "zoomed", "iconic"):
                    data["window_state"] = saved["window_state"]
        except Exception:
            pass
    return data


def save_settings(settings):
    try:
        target = resolve_settings_write_path()
        target.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    except Exception:
        pass


def get_fixed_width_fonts(root):
    seen = set()
    fixed = []
    for fam in sorted(font.families(root), key=str.lower):
        if fam.startswith("@") or fam in seen:
            continue
        f = font.Font(root=root, family=fam, size=10)
        if f.metrics("fixed"):
            seen.add(fam)
            fixed.append(fam)
    if not fixed:
        fixed = ["Consolas", "Courier New", "Lucida Console"]
    return fixed


def format_bytes(size_bytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def format_metadata_entry(key, value):
    parsed = None
    if isinstance(value, (dict, list)):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                candidate = json.loads(stripped)
                if isinstance(candidate, (dict, list)):
                    parsed = candidate
            except Exception:
                parsed = None

    if parsed is not None:
        pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
        indented = "\n".join(f"    {line}" for line in pretty.splitlines())
        return [f"{key} :", indented]

    text = str(value)
    if "\n" in text:
        indented = "\n".join(f"    {line}" for line in text.splitlines())
        return [f"{key} :", indented]

    return [f"{key:<40} : {text}"]


def _has_hat_markers(tensor_names):
    has_rg = False
    has_hat_sub = False
    for name in tensor_names:
        if ".residual_group." in name:
            has_rg = True
        if ".overlap_attn." in name or ".conv_block.cab." in name or name.startswith("relative_position_index_OCA"):
            has_hat_sub = True
        if has_rg and has_hat_sub:
            return True
    return False


def _has_lumina_family_markers(tensor_names, path_str=""):
    lower_path = str(path_str or "").lower()
    if any(token in lower_path for token in ("lumina", "nextdit", "next_dit", "anima")):
        return True
    for name in tensor_names:
        if name.startswith(("noise_refiner.", "context_refiner.", "cap_embedder.")):
            return True
    return False


def categorize_tensor(name, is_hat_upscaler=False):
    if any(marker in name for marker in LORA_MARKERS):
        lower = name.lower()
        if any(tag in lower for tag in ("text_encoder", "te1", "te2", "te3", "clip", "t5", "gemma", "llama", "qwen")):
            return "LoRA (Text Encoder)"
        return "LoRA (Transformer / Backbone)"

    if is_hat_upscaler:
        if ".overlap_attn." in name:
            return "HAT Overlapping Cross-Attention (OCAB)"
        if ".conv_block.cab." in name:
            return "HAT Channel Attention Block (CAB)"
        if ".residual_group." in name:
            return "HAT Hybrid Attention Group (RHAG)"

    for prefix, label in _SORTED_CATEGORY_RULES:
        if name.startswith(prefix):
            return label
    if "." in name:
        return f"Other ({name.split('.', 1)[0]})"
    if "_" in name:
        return f"Other ({name.split('_', 1)[0]})"
    return "Root / Uncategorized"


def get_reported_type(metadata):
    reported = metadata.get("ss_base_model_version") or metadata.get("modelspec.architecture")
    if reported is not None and str(reported).strip():
        return str(reported).strip()
    return "None / Unspecified"


def is_likely_checkpoint(categories):
    cat_set = set(categories.keys())
    has_backbone = bool(cat_set & BACKBONE_CATEGORIES)
    has_text = bool(cat_set & (TEXT_ENCODER_CATEGORIES | LLM_CATEGORIES))
    has_vae = any(c == "VAE (Autoencoder)" or c.startswith("VAE ") for c in cat_set)
    return has_backbone and has_text and has_vae


def _metadata_looks_like_upscaler(metadata):
    if not isinstance(metadata, dict):
        return False
    upscaler_keys = {"overlap_ratio", "compress_ratio", "squeeze_factor", "conv_scale", "upsampler"}
    return bool(upscaler_keys & set(metadata.keys()))


def _infer_text_encoder_subtype(cat_set, keys):
    if "T5-XXL Text Encoder" in cat_set or "T5 Encoder Transformer Blocks" in cat_set or "T5 Shared Token Embeddings" in cat_set:
        return "T5 Text Encoder"
    if "OpenCLIP-G Text Encoder" in cat_set or "text_encoders.clip_g" in keys:
        return "OpenCLIP Text Encoder"
    if "CLIP-L Text Encoder" in cat_set or "CLIP Text Encoder" in cat_set:
        return "CLIP Text Encoder"
    if "Llama Text Encoder" in cat_set:
        return "Llama Text Encoder"
    if "Gemma Text Encoder" in cat_set:
        return "Gemma Text Encoder"
    return "Text Encoder"


def infer_architecture(
    categories,
    metadata,
    total_params=0,
    total_bytes=0,
    global_dtypes=None,
    tensor_lines=None,
    filepath=None,
):
    spec_arch = str(metadata.get("modelspec.architecture") or "").strip().lower()
    base_ver = str(metadata.get("ss_base_model_version") or "").strip().lower()
    dtypes = global_dtypes or {}
    cat_set = set(categories.keys())
    keys = " ".join(categories.keys())
    tensor_names = [line.rsplit(" | ", 1)[-1] for line in (tensor_lines or [])]
    has_lumina_family = _has_lumina_family_markers(tensor_names, filepath)

    dit_mmdit_labels = (
        "DiT / MMDiT Transformer Backbone",
        "MMDiT Single Layers (AuraFlow / DiT)",
        "MMDiT Double Layers (AuraFlow / DiT)",
        "DiT Single-Stream Blocks (HiDream)",
        "DiT Double-Stream Blocks (HiDream)",
        "DiT / Transformer Blocks (transformer_blocks.)",
        "Flux / DiT Double Blocks",
        "DiT / Video Transformer Blocks (Wan / Hunyuan)",
        "DiT / Transformer Layers",
    )

    if "anima/lora" in spec_arch or (base_ver == "anima" and "lora" in spec_arch):
        inferred = "Anima LoRA Adapter"
    else:
        vae_bytes = sum(
            stats.get("bytes", 0)
            for cat, stats in categories.items()
            if cat.startswith("VAE ") or cat == "VAE (Autoencoder)"
        )
        text_encoder_bytes = sum(
            stats.get("bytes", 0)
            for cat, stats in categories.items()
            if cat in TEXT_ENCODER_CATEGORIES
        )
        llm_bytes = sum(
            stats.get("bytes", 0)
            for cat, stats in categories.items()
            if cat in LLM_CATEGORIES
        )
        upscaler_bytes = sum(
            stats.get("bytes", 0)
            for cat, stats in categories.items()
            if cat in UPSCALER_CATEGORIES or cat == "T2I-Adapter / Upscaler Residual Body"
        )
        has_upscaler_structure = bool(cat_set & UPSCALER_STRUCTURAL_MARKERS) or _metadata_looks_like_upscaler(metadata)
        has_diffusion_backbone = any(
            k in keys
            for k in (
                "UNet / Diffusion Backbone (LDM)",
                "Diffusion / Transformer Backbone (net.)",
                *dit_mmdit_labels,
            )
        )
        is_upscaler_candidate = (
            upscaler_bytes > 0
            and total_bytes > 0
            and (upscaler_bytes / total_bytes) >= 0.75
            and not (cat_set & (TEXT_ENCODER_CATEGORIES | LLM_CATEGORIES))
            and not any(
                k in keys
                for k in (
                    "UNet / Diffusion Backbone (LDM)",
                    "Diffusion / Transformer Backbone (net.)",
                    *dit_mmdit_labels,
                )
            )
            and ("DiT / Transformer Layers" not in cat_set or has_upscaler_structure)
        )

        u8_count = dtypes.get("U8", {}).get("count", 0) if isinstance(dtypes.get("U8"), dict) else 0
        has_meaningful_u8 = u8_count >= 4

        if vae_bytes > 0 and not has_diffusion_backbone and total_bytes > 0 and (vae_bytes / total_bytes) >= 0.8:
            prefixes = set()
            for t_name in tensor_names:
                if "." in t_name:
                    prefixes.add(t_name.split(".", 1)[0])
            if "bn" in prefixes:
                inferred = "Flux 2 VAE"
            elif "conv1" in prefixes or "conv2" in prefixes:
                inferred = "Qwen Image VAE"
            else:
                inferred = "VAE (Autoencoder)"
        elif is_upscaler_candidate:
            if "ESRGAN / RRDBNet Input Conv" in cat_set or "ESRGAN / RRDBNet Residual-in-Residual Blocks" in cat_set or "Upscaler High-Res Refinement Conv" in cat_set:
                inferred = "ESRGAN / RRDBNet Upscaler"
            elif (
                "HAT Hybrid Attention Group (RHAG)" in cat_set
                or "HAT Overlapping Cross-Attention (OCAB)" in cat_set
                or "HAT Channel Attention Block (CAB)" in cat_set
                or "HAT Overlapping Cross-Attention Index" in cat_set
                or "overlap_ratio" in (metadata or {})
            ):
                inferred = "HAT / Hybrid Attention Upscaler"
            elif "Upscaler Relative Position Bias / Tables" in cat_set or "Upscaler Self-Attention Position Index" in cat_set:
                inferred = "HAT / Window Attention Upscaler"
            elif "Upscaler Residual / Attention Groups" in cat_set:
                inferred = "FDAT / Residual Group Upscaler"
            elif "Upscaler Attention / Conv Blocks" in cat_set:
                inferred = "SPAN / Block Upscaler"
            elif "Upscaler Residual Group Pre-Conv" in cat_set:
                inferred = "DAT / Dual Aggregation Upscaler"
            else:
                inferred = "Upscaler / Super-Resolution Model"
        elif cat_set & CONTROL_ADAPTER_CATEGORIES and not has_diffusion_backbone:
            if any(c.startswith("ControlNet") for c in cat_set):
                inferred = "ControlNet Adapter"
            else:
                inferred = "T2I-Adapter"
        elif cat_set & VISION_UTILITY_CATEGORIES and not has_diffusion_backbone:
            if "GFPGAN Face Restoration Decoder" in cat_set:
                inferred = "GFPGAN Face Restoration"
            elif "CodeFormer VQGAN Codebook" in cat_set:
                inferred = "CodeFormer Face Restoration"
            elif any(c.startswith("SAM ") for c in cat_set):
                inferred = "SAM Segmentation Model"
            elif any("Depth" in c for c in cat_set):
                inferred = "Depth Estimation Model"
            else:
                inferred = "Vision Utility Model"
        elif text_encoder_bytes > 0 and not has_diffusion_backbone and total_bytes > 0 and (text_encoder_bytes / total_bytes) >= 0.75:
            inferred = _infer_text_encoder_subtype(cat_set, keys)
        elif llm_bytes > 0 and not has_diffusion_backbone and total_bytes > 0 and (llm_bytes / total_bytes) >= 0.75:
            inferred = "LLM / Language Model"
        elif has_lumina_family or ("anima" in spec_arch or "anima" in base_ver):
            inferred = "Lumina / Next-DiT / Anima Family"
        elif "DiT / Transformer Layers" in keys and ("Text Embedder" in keys or ("I8" in dtypes or has_meaningful_u8)):
            if 3_500_000_000 <= total_params <= 7_500_000_000:
                inferred = "MOSS / Quantized DiT Family"
            else:
                inferred = "DiT / Transformer Backbone"
        elif any(label in keys for label in dit_mmdit_labels):
            inferred = "DiT / Flux / MMDiT Family"
        elif "Diffusion / Transformer Backbone (net.)" in keys:
            if has_meaningful_u8 and "BF16" in dtypes and 3_500_000_000 <= total_params <= 7_500_000_000:
                inferred = "MOSS / Quantized DiT Family"
            elif 1_500_000_000 <= total_params <= 3_500_000_000:
                inferred = "Lumina / Next-DiT / Anima Family"
            else:
                inferred = "Diffusion Backbone (net.)"
        elif "UNet / Diffusion Backbone (LDM)" in keys and has_meaningful_u8 and "BF16" in dtypes and 3_500_000_000 <= total_params <= 7_500_000_000:
            inferred = "MOSS / Quantized DiT Family"
        elif "OpenCLIP-G Text Encoder" in keys:
            inferred = "SDXL / Pony / Illustrious Family"
        elif "LoRA" in keys or "Diffusion Backbone / LoRA Weights" in keys or "LyCORIS" in keys or "DoRA Magnitude Scale" in cat_set:
            inferred = "LoRA / LyCORIS Adapter"
        elif "Textual Inversion (Embedding)" in cat_set:
            inferred = "Textual Inversion Embedding"
        elif "AnimateDiff Motion Module" in cat_set:
            inferred = "AnimateDiff Motion Module"
        elif "IP-Adapter Image Projection" in cat_set or "IP-Adapter Attention Layers" in cat_set:
            inferred = "IP-Adapter"
        elif "CLIP Text Encoder" in keys and "UNet / Diffusion Backbone (LDM)" in keys:
            inferred = "SD 1.x / 2.x Family"
        elif "UNet / Diffusion Backbone (LDM)" in keys:
            inferred = "Standalone Diffusion UNet"
        elif vae_bytes > 0 and not has_diffusion_backbone:
            inferred = "Standalone VAE"
        else:
            inferred = "Custom / Unknown"

    if is_likely_checkpoint(categories) and not inferred.endswith("Checkpoint"):
        inferred = f"{inferred} Checkpoint"

    return inferred


def inspect_safetensors(filepath):
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {filepath}")

    file_size = path.stat().st_size
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError("File is too small to be a valid safetensors file.")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        if header_len > file_size - 8:
            raise ValueError("Corrupt header length exceeds file size.")
        header_raw = f.read(header_len)

    header = json.loads(header_raw.decode("utf-8"))
    metadata = header.pop("__metadata__", {})
    clean_meta = metadata if isinstance(metadata, dict) else {}

    sorted_names = sorted(header.keys())
    is_hat_upscaler = _has_hat_markers(sorted_names) or "overlap_ratio" in clean_meta

    categories = defaultdict(lambda: {"count": 0, "params": 0, "bytes": 0, "dtypes": defaultdict(int)})
    global_dtypes = defaultdict(lambda: {"count": 0, "params": 0, "bytes": 0})
    tensor_lines = []

    total_params = 0
    total_tensor_bytes = 0

    for name in sorted_names:
        info = header[name]
        dtype = info.get("dtype", "UNKNOWN")
        shape = info.get("shape", [])
        offsets = info.get("data_offsets", [0, 0])

        num_params = 1
        for dim in shape:
            num_params *= dim
        if not shape:
            num_params = 1

        byte_len = offsets[1] - offsets[0]
        if byte_len <= 0 and dtype in DTYPE_SIZES:
            byte_len = num_params * DTYPE_SIZES[dtype]

        cat = categorize_tensor(name, is_hat_upscaler=is_hat_upscaler)
        categories[cat]["count"] += 1
        categories[cat]["params"] += num_params
        categories[cat]["bytes"] += byte_len
        categories[cat]["dtypes"][dtype] += 1

        global_dtypes[dtype]["count"] += 1
        global_dtypes[dtype]["params"] += num_params
        global_dtypes[dtype]["bytes"] += byte_len

        total_params += num_params
        total_tensor_bytes += byte_len

        shape_str = "x".join(str(d) for d in shape) if shape else "scalar"
        tensor_lines.append(f"{dtype:<10} | {shape_str:<22} | {format_bytes(byte_len):>10} | {name}")

    return {
        "path": path,
        "file_size": file_size,
        "header_len": header_len,
        "tensor_count": len(header),
        "total_params": total_params,
        "total_tensor_bytes": total_tensor_bytes,
        "categories": dict(categories),
        "global_dtypes": dict(global_dtypes),
        "metadata": clean_meta,
        "tensor_lines": tensor_lines,
    }


def format_report(parsed, show_all_tensors=True):
    path = parsed["path"]
    file_size = parsed["file_size"]
    header_len = parsed["header_len"]
    categories = parsed["categories"]
    global_dtypes = parsed["global_dtypes"]
    metadata = parsed["metadata"]
    total_params = parsed["total_params"]
    total_tensor_bytes = parsed["total_tensor_bytes"]

    reported_type = get_reported_type(metadata)
    inferred_type = infer_architecture(
        categories,
        metadata,
        total_params=total_params,
        total_bytes=total_tensor_bytes,
        global_dtypes=global_dtypes,
        tensor_lines=parsed["tensor_lines"],
        filepath=path,
    )

    lines = []
    lines.append("General")
    lines.append(f"Complete name                            : {path.resolve()}")
    lines.append(f"File size                                : {format_bytes(file_size)} ({file_size:,} bytes)")
    lines.append(f"Header size                              : {format_bytes(header_len)} ({header_len:,} bytes)")
    lines.append(f"Reported type                            : {reported_type}")
    lines.append(f"Inferred type                            : {inferred_type}")
    lines.append(f"Total tensors                            : {parsed['tensor_count']:,}")
    lines.append(f"Total parameters                         : {total_params:,} ({total_params / 1e9:.3f}B)")
    lines.append(f"Tensor payload size                      : {format_bytes(total_tensor_bytes)}")
    lines.append("")

    lines.append("Tensor Categories")
    for cat, stats in sorted(categories.items(), key=lambda x: x[1]["bytes"], reverse=True):
        dtype_summary = ", ".join(f"{k} ({v})" for k, v in sorted(stats["dtypes"].items()))
        pct = (stats["bytes"] / total_tensor_bytes * 100) if total_tensor_bytes else 0
        lines.append(f"{cat:<40} : {stats['count']:>5} tensors | {format_bytes(stats['bytes']):>10} ({pct:5.1f}%) | {stats['params']:>13,} params | [{dtype_summary}]")
    lines.append("")

    lines.append("Data Types (Precision Breakdown)")
    for dt, stats in sorted(global_dtypes.items(), key=lambda x: x[1]["bytes"], reverse=True):
        pct = (stats["bytes"] / total_tensor_bytes * 100) if total_tensor_bytes else 0
        lines.append(f"{dt:<40} : {stats['count']:>5} tensors | {format_bytes(stats['bytes']):>10} ({pct:5.1f}%) | {stats['params']:>13,} params")
    lines.append("")

    if metadata:
        lines.append("Embedded Metadata (__metadata__)")
        for k, v in sorted(metadata.items()):
            lines.extend(format_metadata_entry(k, v))
        lines.append("")

    if show_all_tensors:
        lines.append("All Tensors (Sorted Alphabetically)")
        lines.append(f"{'DType':<10} | {'Shape':<22} | {'Size':>10} | Tensor Name")
        lines.append("-" * 95)
        lines.extend(parsed["tensor_lines"])

    return "\n".join(lines), path.name


class ConfirmDialog(tk.Toplevel):
    def __init__(self, parent, title, heading, body, confirm_text, cancel_text, palette, dark, icon_photo=None, ico_path=None):
        super().__init__(parent)
        self.withdraw()
        self.title(title)
        self.transient(parent)
        self.resizable(False, False)
        self.result = False

        self.configure(bg=palette["surface"])
        if ico_path and Path(ico_path).is_file():
            try:
                self.iconbitmap(str(ico_path))
            except Exception:
                pass
        elif icon_photo is not None:
            try:
                self.iconphoto(False, icon_photo)
            except Exception:
                pass

        outer = ttk.Frame(self, padding=14)
        outer.pack(fill=tk.BOTH, expand=True)

        box = ttk.Labelframe(outer, text=heading, padding=12)
        box.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        ttk.Label(box, text=body, justify=tk.LEFT, wraplength=420).pack(anchor=tk.W)

        btn_row = ttk.Frame(outer)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text=cancel_text, command=self._cancel).pack(side=tk.RIGHT)
        ttk.Button(btn_row, text=confirm_text, command=self._confirm).pack(side=tk.RIGHT, padx=(0, 6))

        self.bind("<Return>", lambda _e: self._confirm())
        self.bind("<Escape>", lambda _e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        self.update_idletasks()
        if parent.winfo_viewable():
            px = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_reqwidth()) // 2
            py = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_reqheight()) // 2
        else:
            px = (self.winfo_screenwidth() - self.winfo_reqwidth()) // 2
            py = (self.winfo_screenheight() - self.winfo_reqheight()) // 2
        self.geometry(f"+{max(0, px)}+{max(0, py)}")
        apply_windows_titlebar_theme(self, dark)
        apply_windows_app_icon(self, ico_path)
        self.deiconify()
        apply_windows_app_icon(self, ico_path)
        self.grab_set()

    def _confirm(self):
        self.result = True
        self.destroy()

    def _cancel(self):
        self.result = False
        self.destroy()


class SettingsDialog(tk.Toplevel):
    def __init__(self, parent, current_settings, fixed_fonts, palette, dark, on_apply, on_reset, on_installed, on_uninstalled, icon_photo=None, ico_path=None):
        super().__init__(parent)
        self.withdraw()
        self.title("TensorInfo Settings")
        self.transient(parent)
        self.resizable(False, False)
        self.current_settings = current_settings
        self.on_apply = on_apply
        self.on_reset = on_reset
        self.on_installed = on_installed
        self.on_uninstalled = on_uninstalled
        self.palette = palette
        self._icon_photo = icon_photo
        self._ico_path = ico_path

        self.configure(bg=palette["surface"])
        if self._ico_path and Path(self._ico_path).is_file():
            try:
                self.iconbitmap(str(self._ico_path))
            except Exception:
                pass
        elif self._icon_photo is not None:
            try:
                self.iconphoto(False, self._icon_photo)
            except Exception:
                pass

        outer = ttk.Frame(self, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        # Display Settings
        disp_group = ttk.Labelframe(outer, text="Display Settings", padding=10)
        disp_group.pack(fill=tk.X, pady=(0, 8))

        self.all_tensors_var = tk.BooleanVar(value=bool(current_settings.get("show_all_tensors", True)))
        ttk.Checkbutton(disp_group, text="Show All Tensors", variable=self.all_tensors_var).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 6)
        )

        ttk.Label(disp_group, text="Display Scrollbars:").grid(row=1, column=0, sticky=tk.W, pady=(0, 6), padx=(0, 12))
        self.scroll_mode_var = tk.StringVar(value=normalize_scrollbar_mode(current_settings.get("scrollbar_mode")))
        ttk.Combobox(
            disp_group,
            textvariable=self.scroll_mode_var,
            values=list(SCROLLBAR_MODES),
            state="readonly",
            width=22,
        ).grid(row=1, column=1, sticky=tk.W, pady=(0, 6))

        self.wrap_var = tk.BooleanVar(value=bool(current_settings.get("word_wrap", False)))
        ttk.Checkbutton(disp_group, text="Word Wrap", variable=self.wrap_var).grid(
            row=2, column=0, columnspan=2, sticky=tk.W
        )

        # Font Settings
        font_group = ttk.Labelframe(outer, text="Font Settings", padding=10)
        font_group.pack(fill=tk.X, pady=(0, 8))
        font_group.columnconfigure(1, weight=1)

        ttk.Label(font_group, text="Fixed-Width Font:").grid(row=0, column=0, sticky=tk.W, pady=(0, 6), padx=(0, 12))
        available = list(fixed_fonts)
        if current_settings["font_family"] not in available:
            available.insert(0, current_settings["font_family"])
        self.font_var = tk.StringVar(value=current_settings["font_family"])
        ttk.Combobox(font_group, textvariable=self.font_var, values=available, state="readonly", width=32).grid(
            row=0, column=1, sticky=tk.EW, pady=(0, 6)
        )

        ttk.Label(font_group, text="Font Size:").grid(row=1, column=0, sticky=tk.W, padx=(0, 12))
        self.size_var = tk.IntVar(value=current_settings["font_size"])
        ttk.Spinbox(font_group, from_=6, to=36, textvariable=self.size_var, width=8).grid(
            row=1, column=1, sticky=tk.W
        )

        # Shell integration
        shell_group = ttk.Labelframe(outer, text="Shell integration", padding=10)
        shell_group.pack(fill=tk.X, pady=(0, 8))
        shell_group.columnconfigure(0, weight=1)

        ttk.Label(shell_group, text="Install to AppData").grid(row=0, column=0, sticky=tk.W, pady=(0, 6))
        self.appdata_btn = ttk.Button(shell_group, width=12, command=self._toggle_appdata)
        self.appdata_btn.grid(row=0, column=1, sticky=tk.E, pady=(0, 6))

        ttk.Label(shell_group, text=".safetensors file registration").grid(row=1, column=0, sticky=tk.W)
        self.reg_btn = ttk.Button(shell_group, width=12, command=self._toggle_registration)
        self.reg_btn.grid(row=1, column=1, sticky=tk.E)

        # About
        about_group = ttk.Labelframe(outer, text="About", padding=10)
        about_group.pack(fill=tk.X, pady=(0, 10))

        install_status = "Installed to AppData" if is_running_from_appdata() else "Not Installed"
        ttk.Label(about_group, text=f"TensorInfo v{APP_VERSION} by firecat").pack(anchor=tk.W)
        ttk.Label(about_group, text=install_status, style="Muted.TLabel").pack(anchor=tk.W, pady=(2, 0))
        ttk.Label(about_group, text="Inspired by MediaInfo by Atak_Snajpera and Zenitram").pack(anchor=tk.W, pady=(2, 0))

        lic_row = ttk.Frame(about_group)
        lic_row.pack(anchor=tk.W, pady=(2, 0))
        ttk.Label(lic_row, text="All code is licensed under ").pack(side=tk.LEFT)
        link_lbl = ttk.Label(lic_row, text="WTFPL", style="Link.TLabel", cursor="hand2")
        link_lbl.pack(side=tk.LEFT)
        link_lbl.bind("<Button-1>", lambda _e: webbrowser.open_new(WTFPL_URL))

        self._refresh_shell_buttons()

        # Bottom buttons: Apply, Reset, Cancel
        btn_row = ttk.Frame(outer)
        btn_row.pack(fill=tk.X)

        ttk.Button(btn_row, text="Cancel", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(btn_row, text="Reset", command=self._reset).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(btn_row, text="Apply", command=self._apply).pack(side=tk.RIGHT, padx=(0, 6))

        self.update_idletasks()
        px = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_reqwidth()) // 2
        py = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_reqheight()) // 2
        self.geometry(f"+{max(0, px)}+{max(0, py)}")
        apply_windows_titlebar_theme(self, dark)
        apply_windows_app_icon(self, self._ico_path)
        self.deiconify()
        apply_windows_app_icon(self, self._ico_path)
        self.grab_set()

    def _refresh_shell_buttons(self):
        self.appdata_btn.config(text="Uninstall" if is_installed_to_appdata() else "Install")
        self.reg_btn.config(text="Unregister" if is_filetype_registered() else "Register")

    def _toggle_appdata(self):
        if is_installed_to_appdata():
            callback = self.on_uninstalled
            try:
                self.grab_release()
            except Exception:
                pass
            if is_running_from_appdata():
                # Exit the running AppData instance first so its own file handles close immediately
                prepare_uninstall_shell()
                spawn_detached_cleanup_worker()
                self.destroy()
                if callback:
                    callback()
            else:
                uninstall_from_appdata(parent_window=self)
                self.destroy()
                if callback:
                    callback()
        else:
            form_vals = self._collect_form_values()
            dest_script = install_to_appdata(form_vals)
            if self.on_installed:
                self.on_installed(dest_script)
            else:
                self.destroy()

    def _toggle_registration(self):
        if is_filetype_registered():
            unregister_filetype()
        else:
            ico = appdata_ico_path()
            if is_installed_to_appdata():
                target = appdata_script_path()
                ico_path = ico if (ico and ico.is_file()) else None
            else:
                target = Path(__file__).resolve()
                ico_path = None
            register_filetype(target, ico_path)
        self._refresh_shell_buttons()

    def _collect_form_values(self):
        try:
            size = int(self.size_var.get())
        except (ValueError, tk.TclError):
            size = DEFAULT_SETTINGS["font_size"]
        size = max(6, min(36, size))
        family = self.font_var.get() or DEFAULT_SETTINGS["font_family"]
        mode = normalize_scrollbar_mode(self.scroll_mode_var.get())
        return {
            "font_family": family,
            "font_size": size,
            "scrollbar_mode": mode,
            "word_wrap": bool(self.wrap_var.get()),
            "show_all_tensors": bool(self.all_tensors_var.get()),
        }

    def _apply(self):
        self.on_apply(self._collect_form_values())
        self.destroy()

    def _reset(self):
        self.font_var.set(DEFAULT_SETTINGS["font_family"])
        self.size_var.set(DEFAULT_SETTINGS["font_size"])
        self.scroll_mode_var.set(DEFAULT_SETTINGS["scrollbar_mode"])
        self.wrap_var.set(DEFAULT_SETTINGS["word_wrap"])
        self.all_tensors_var.set(DEFAULT_SETTINGS["show_all_tensors"])
        if self.on_reset:
            self.on_reset({
                "font_family": DEFAULT_SETTINGS["font_family"],
                "font_size": DEFAULT_SETTINGS["font_size"],
                "scrollbar_mode": DEFAULT_SETTINGS["scrollbar_mode"],
                "word_wrap": DEFAULT_SETTINGS["word_wrap"],
                "show_all_tensors": DEFAULT_SETTINGS["show_all_tensors"],
            })
        self.destroy()


class TensorInfoApp:
    def __init__(self, root, initial_file=None):
        self.root = root
        self.root.withdraw()
        self.root.title("TensorInfo")

        set_windows_app_user_model_id()

        self._icon_photo = None
        self._ico_path = None
        if is_running_from_appdata() or is_installed_to_appdata():
            self._ico_path = ensure_appdata_ico_file()

        if self._ico_path and self._ico_path.is_file():
            try:
                self.root.iconbitmap(str(self._ico_path))
            except Exception:
                pass
        else:
            try:
                self._icon_photo = build_tk_16x16_photo(root)
                self.root.iconphoto(False, self._icon_photo)
            except Exception:
                pass

        self.dark_mode = is_windows_dark_mode()
        self.palette = configure_ttk_theme(root, self.dark_mode)
        self.settings = load_settings()
        self.fixed_fonts = get_fixed_width_fonts(root)
        self._hide_timer = None
        self._parsed_data = None
        self._save_state_job = None

        self._restore_window_geometry()

        # Top toolbar
        toolbar = ttk.Frame(root, padding=(8, 6))
        toolbar.pack(fill=tk.X)

        ttk.Button(toolbar, text="Open .safetensors...", command=self.browse_file).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(toolbar, text="Copy Report", command=self.copy_report).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(toolbar, text="Save as .txt...", command=self.save_txt).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(toolbar, text="Settings...", command=self.open_settings).pack(side=tk.LEFT)

        self.status_lbl = ttk.Label(toolbar, text="Ready", style="Muted.TLabel")
        self.status_lbl.pack(side=tk.RIGHT)

        # Viewer grid
        viewer_frame = ttk.Frame(root)
        viewer_frame.pack(fill=tk.BOTH, expand=True)
        viewer_frame.grid_rowconfigure(0, weight=1)
        viewer_frame.grid_columnconfigure(0, weight=1)

        self.text_font = font.Font(
            root=root,
            family=self.settings["font_family"],
            size=self.settings["font_size"],
        )

        self.v_scroll = ttk.Scrollbar(viewer_frame, orient=tk.VERTICAL)
        self.h_scroll = ttk.Scrollbar(viewer_frame, orient=tk.HORIZONTAL)

        wrap_mode = tk.WORD if self.settings.get("word_wrap") else tk.NONE
        self.text_area = tk.Text(
            viewer_frame,
            wrap=wrap_mode,
            font=self.text_font,
            bg=self.palette["bg"],
            fg=self.palette["fg"],
            insertbackground=self.palette["fg"],
            selectbackground=self.palette["select_bg"],
            borderwidth=0,
            highlightthickness=0,
            padx=12,
            pady=10,
            yscrollcommand=self._on_yscroll,
            xscrollcommand=self._on_xscroll,
        )
        self.text_area.grid(row=0, column=0, sticky=tk.NSEW)

        self.v_scroll.configure(command=self.text_area.yview)
        self.h_scroll.configure(command=self.text_area.xview)

        for widget in (self.root, toolbar, viewer_frame, self.text_area, self.v_scroll, self.h_scroll):
            widget.bind("<MouseWheel>", self._on_movement_event, add="+")
            widget.bind("<Shift-MouseWheel>", self._on_movement_event, add="+")
            widget.bind("<Button-4>", self._on_movement_event, add="+")
            widget.bind("<Button-5>", self._on_movement_event, add="+")
            widget.bind("<Motion>", self._on_movement_event, add="+")
            widget.bind("<ButtonPress>", self._on_movement_event, add="+")
            widget.bind("<Key>", self._on_movement_event, add="+")

        self.root.bind("<Configure>", self._on_window_configure, add="+")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        if initial_file:
            self.load_file(initial_file)
        else:
            self.set_text(
                "No file loaded. Click 'Open .safetensors...' or right-click a .safetensors file in Explorer."
            )

        self._apply_scrollbar_mode()
        self.root.update_idletasks()
        apply_windows_app_icon(self.root, self._ico_path)
        self.root.deiconify()
        apply_windows_app_icon(self.root, self._ico_path)

    def _restore_window_geometry(self):
        w = self.settings.get("window_width", DEFAULT_SETTINGS["window_width"])
        h = self.settings.get("window_height", DEFAULT_SETTINGS["window_height"])
        x = self.settings.get("window_x")
        y = self.settings.get("window_y")
        if x is not None and y is not None:
            self.root.geometry(f"{w}x{h}+{x}+{y}")
        else:
            self.root.geometry(f"{w}x{h}")

        state = self.settings.get("window_state", "normal")
        if state in ("zoomed", "iconic"):
            try:
                self.root.state(state)
            except tk.TclError:
                pass

    def _capture_window_state(self):
        try:
            state = self.root.state()
        except tk.TclError:
            state = "normal"
        if state not in ("normal", "zoomed", "iconic"):
            state = "normal"
        self.settings["window_state"] = state
        if state == "normal":
            self.settings["window_width"] = max(200, self.root.winfo_width())
            self.settings["window_height"] = max(150, self.root.winfo_height())
            self.settings["window_x"] = self.root.winfo_x()
            self.settings["window_y"] = self.root.winfo_y()

    def _on_window_configure(self, event):
        if event.widget is not self.root:
            return
        if self._save_state_job is not None:
            self.root.after_cancel(self._save_state_job)
        self._save_state_job = self.root.after(200, self._flush_window_state)

    def _flush_window_state(self):
        self._save_state_job = None
        self._capture_window_state()
        save_settings(self.settings)

    def _on_close(self):
        self._cancel_hide_timer()
        if self._save_state_job is not None:
            self.root.after_cancel(self._save_state_job)
            self._save_state_job = None
        self._capture_window_state()
        save_settings(self.settings)
        self.root.destroy()

    def _scrollbar_mode(self):
        return normalize_scrollbar_mode(self.settings.get("scrollbar_mode"))

    def _cancel_hide_timer(self):
        if self._hide_timer is not None:
            self.root.after_cancel(self._hide_timer)
            self._hide_timer = None

    def _show_scrollbars_now(self):
        if self._scrollbar_mode() == "never":
            self._hide_scrollbars_now()
            return
        self.v_scroll.grid(row=0, column=1, sticky=tk.NS)
        if not self.settings.get("word_wrap"):
            self.h_scroll.grid(row=1, column=0, sticky=tk.EW)
        else:
            self.h_scroll.grid_remove()

    def _hide_scrollbars_now(self):
        self._cancel_hide_timer()
        self.v_scroll.grid_remove()
        self.h_scroll.grid_remove()

    def _trigger_movement_reveal(self):
        mode = self._scrollbar_mode()
        if mode == "never":
            self._hide_scrollbars_now()
            return
        if mode == "always":
            self._cancel_hide_timer()
            self._show_scrollbars_now()
            return
        self._show_scrollbars_now()
        self._cancel_hide_timer()
        self._hide_timer = self.root.after(SCROLLBAR_TIMEOUT_MS, self._hide_scrollbars_now)

    def _apply_scrollbar_mode(self):
        mode = self._scrollbar_mode()
        if mode == "always":
            self._cancel_hide_timer()
            self._show_scrollbars_now()
        else:
            self._hide_scrollbars_now()

    def _on_yscroll(self, first, last):
        self.v_scroll.set(first, last)
        if self._scrollbar_mode() == "always":
            self._show_scrollbars_now()

    def _on_xscroll(self, first, last):
        self.h_scroll.set(first, last)
        if self._scrollbar_mode() == "always":
            self._show_scrollbars_now()

    def _on_movement_event(self, _event=None):
        if self._scrollbar_mode() == "movement":
            self._trigger_movement_reveal()

    def _render_loaded_file(self):
        if not self._parsed_data:
            return
        report, filename = format_report(
            self._parsed_data,
            show_all_tensors=bool(self.settings.get("show_all_tensors", True)),
        )
        self.set_text(report)
        self.root.title(f"TensorInfo - {filename}")

    def _relaunch_from_appdata(self, dest_script):
        self._cancel_hide_timer()
        if self._save_state_job is not None:
            self.root.after_cancel(self._save_state_job)
            self._save_state_job = None
        self._capture_window_state()
        save_settings(self.settings)
        extra = [str(self._parsed_data["path"])] if self._parsed_data else []
        launch_script_detached(dest_script, extra)
        self.root.quit()
        os._exit(0)

    def _exit_after_uninstall(self):
        self._cancel_hide_timer()
        if self._save_state_job is not None:
            self.root.after_cancel(self._save_state_job)
            self._save_state_job = None
        self.root.quit()
        os._exit(0)

    def open_settings(self):
        SettingsDialog(
            self.root,
            self.settings,
            self.fixed_fonts,
            self.palette,
            self.dark_mode,
            self.apply_settings,
            self.apply_settings,
            self._relaunch_from_appdata,
            self._exit_after_uninstall,
            icon_photo=self._icon_photo,
            ico_path=self._ico_path,
        )

    def apply_settings(self, new_settings):
        prev_show_all = bool(self.settings.get("show_all_tensors", True))
        self.settings.update(new_settings)
        self.settings["scrollbar_mode"] = normalize_scrollbar_mode(self.settings.get("scrollbar_mode"))
        self.text_font.configure(family=self.settings["font_family"], size=self.settings["font_size"])
        self.text_area.configure(wrap=tk.WORD if self.settings.get("word_wrap") else tk.NONE)
        if prev_show_all != bool(self.settings.get("show_all_tensors", True)):
            self._render_loaded_file()
        self._apply_scrollbar_mode()
        save_settings(self.settings)
        wrap_label = "on" if self.settings.get("word_wrap") else "off"
        all_label = "on" if self.settings.get("show_all_tensors", True) else "off"
        self.status_lbl.config(
            text=f"Font: {self.settings['font_family']} {self.settings['font_size']}pt | Wrap: {wrap_label} | All Tensors: {all_label} | Scrollbars: {self.settings['scrollbar_mode']}"
        )

    def set_text(self, content):
        self.text_area.configure(state=tk.NORMAL)
        self.text_area.delete("1.0", tk.END)
        self.text_area.insert("1.0", content)
        self.text_area.configure(state=tk.DISABLED)

    def load_file(self, filepath):
        try:
            self._parsed_data = inspect_safetensors(filepath)
            self._render_loaded_file()
            self.status_lbl.config(text=f"Loaded: {self._parsed_data['path'].name}")
        except Exception as e:
            self._parsed_data = None
            self.set_text(f"Error parsing file:\n{e}")
            self.status_lbl.config(text="Error")

    def browse_file(self):
        filepath = filedialog.askopenfilename(
            title="Select Safetensors File",
            filetypes=[("Safetensors files", "*.safetensors"), ("All files", "*.*")]
        )
        if filepath:
            self.load_file(filepath)

    def copy_report(self):
        content = self.text_area.get("1.0", tk.END).strip()
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.status_lbl.config(text="Copied to clipboard")

    def save_txt(self):
        default_name = (
            f"{self._parsed_data['path'].stem}.txt"
            if self._parsed_data and self._parsed_data.get("path")
            else "tensorinfo_report.txt"
        )
        filepath = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
            initialfile=default_name,
        )
        if filepath:
            Path(filepath).write_text(self.text_area.get("1.0", tk.END), encoding="utf-8")
            self.status_lbl.config(text=f"Saved to {Path(filepath).name}")


if __name__ == "__main__":
    hide_attached_console()
    parser = argparse.ArgumentParser(description="MediaInfo-style GUI inspector for .safetensors files.")
    parser.add_argument("file", nargs="?", help="Path to .safetensors file")
    parser.add_argument("--no-handoff", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cleanup-appdata", action="store_true", help=argparse.SUPPRESS)
    args, unknown = parser.parse_known_args()

    if args.cleanup_appdata:
        run_appdata_cleanup_worker()
        sys.exit(0)

    forwarded = [args.file] if args.file else []
    forwarded.extend(unknown)

    if not args.no_handoff and maybe_hand_off_to_appdata(forwarded):
        sys.exit(0)

    root = tk.Tk()
    app = TensorInfoApp(root, initial_file=args.file)
    root.mainloop()
