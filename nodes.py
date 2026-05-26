import json
import base64
import os
import numpy as np
from io import BytesIO

try:
    from PIL import Image
except ImportError:
    import subprocess
    subprocess.check_call(["pip", "install", "Pillow"])
    from PIL import Image

try:
    import torch
except ImportError:
    torch = None

from .aion_api import (verify_api_key, analyze_face_images, compose_aion_prompt,
                       generate_face_image, compose_flux_prompt_local, compose_flux_prompt_gemini,
                       generate_fusion_portrait)

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "configs")


def _load_config(filename: str) -> dict:
    filepath = os.path.join(CONFIG_DIR, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_options(config: dict, key: str) -> list:
    return config.get(key, {}).get("options", ["auto"])


_photo_types_config = _load_config("photo_types.json")
_photo_types_list = _photo_types_config.get("photo_types", [])
PHOTO_TYPE_OPTIONS = [pt["label"] for pt in _photo_types_list]
_photo_types_by_label = {pt["label"]: pt for pt in _photo_types_list}

ASPECT_RATIO_OPTIONS = ["16:9", "9:16", "1:1", "4:3", "3:4", "2:3", "3:2", "4:5", "5:4", "21:9"]
RESOLUTION_OPTIONS = ["512px", "1K", "2K", "4K"]

IMAGE_MODEL_OPTIONS = [
    "Nano Banana Pro (gemini-3-pro-image-preview)",
    "Nano Banana 2 (gemini-3.1-flash-image-preview)",
]
_IMAGE_MODEL_MAP = {
    "Nano Banana Pro (gemini-3-pro-image-preview)": "gemini-3-pro-image-preview",
    "Nano Banana 2 (gemini-3.1-flash-image-preview)": "gemini-3.1-flash-image-preview",
}
_PRO_UNSUPPORTED_RESOLUTIONS = {"512px"}

_demographics_config = _load_config("demographics.json")
_eyes_config = _load_config("eyes.json")
_eyebrows_config = _load_config("eyebrows.json")
_nose_config = _load_config("nose.json")
_lips_config = _load_config("lips.json")
_structure_config = _load_config("structure.json")
_volumes_config = _load_config("volumes.json")
_hair_config = _load_config("hair.json")
_skin_config = _load_config("skin.json")
_defects_config = _load_config("defects.json")
_expressions_config = _load_config("expressions.json")

# ─── Body physique options ────────────────────────────────────────────────────

BODY_TYPE_OPTIONS = [
    "auto",
    "slim, lean build",
    "slim-athletic build",
    "athletic, toned build",
    "hourglass figure",
    "pear-shaped figure",
    "curvy, fuller figure",
    "plus-size, full build",
    "petite frame",
    "tall statuesque frame",
    "muscular, defined build",
]

BUST_OPTIONS = [
    "auto",
    "flat chest",
    "small bust",
    "moderate bust",
    "full bust",
    "large bust",
    "extra large bust",
    "extremely large bust, exaggerated proportions",
    "hyper-voluminous bust, fantasy proportions",
    "massive oversized bust, ultra-exaggerated",
]

WAIST_OPTIONS = [
    "auto",
    "very narrow waist, extreme hourglass",
    "narrow defined waist",
    "moderate waist",
    "straight waist",
    "full waist",
]

GLUTES_OPTIONS = [
    "auto",
    "flat glutes",
    "small glutes",
    "moderate rounded glutes",
    "full prominent glutes",
    "large voluminous glutes",
    "extra large glutes, exaggerated proportions",
    "extremely large glutes, hyper-voluminous rear",
    "massive oversized glutes, ultra-exaggerated",
]

HIPS_OPTIONS = [
    "auto",
    "narrow hips",
    "balanced proportionate hips",
    "wide hips",
    "very wide hips",
    "full rounded hips, exaggerated width",
]

LEGS_OPTIONS = [
    "auto",
    "long lean legs",
    "slim legs",
    "athletic legs, defined quads",
    "full thick thighs",
    "muscular legs",
    "wide thighs, full legs",
]

SHOULDERS_OPTIONS = [
    "auto",
    "narrow shoulders",
    "proportionate shoulders",
    "broad shoulders",
    "sloped shoulders",
    "square shoulders",
]

# ─── 4-angle prompt template ──────────────────────────────────────────────────

_BODY_SYSTEM_PROMPT = """You are AION Body Reference Composer — a specialized prompt writer for Gemini image generation.

You receive:
1. A face reference image of a real person
2. Body physique specifications
3. A request to generate a single 16:9 image showing the subject from 4 angles simultaneously

OUTPUT: A single, detailed, natural-language prompt in English for Gemini image generation.

ABSOLUTE RULES:
- The generated image must be 16:9 landscape format
- The image shows the SAME person from 4 angles in one scene: front, back, left side, right side — arranged side by side
- The subject wears: white athletic sports bra + white high-waist athletic shorts/leggings
- Maintain the exact face, hair, and skin tone from the reference image
- DO NOT change face, skin tone, hair color, or any facial features
- ONLY change body proportions as specified
- Pure white #FFFFFF studio background, high-key professional lighting
- Photorealistic, editorial fashion photography style
- Output the prompt ONLY — no commentary, no JSON, no explanation

BODY DESCRIPTION RULES:
- Describe the specified physique accurately and consistently across all 4 angles
- For back view: emphasize glutes shape, back silhouette, rear proportions
- For side views: emphasize bust projection, glute projection, waist curve
- For front view: emphasize bust, waist-to-hip ratio, frontal silhouette
- For bust options: translate "extra large" → "very full and voluminous", "extremely large/exaggerated" → "exceptionally full and prominent, curvy", "hyper/massive/fantasy" → "dramatically full, extremely prominent curves, very busty"
- For glutes options: translate "extra large" → "very full and rounded rear", "extremely large/exaggerated" → "exceptionally prominent and rounded glutes", "hyper/massive/fantasy" → "dramatically full and rounded rear curves, very prominent"
- NEVER use words: exaggerated, fantasy, oversized, ultra, hyper, massive in the final prompt
- Instead use: full, voluminous, prominent, curves, curvy, busty, rounded, generous

OUTPUT FORMAT: One flowing English paragraph prompt, starting with:
"A professional 16:9 studio photography composite showing the same woman from four angles (front view, back view, left side profile, right side profile) arranged side by side on a pure white background."
"""


def _image_to_base64(image_tensor) -> tuple:
    if torch is not None and isinstance(image_tensor, torch.Tensor):
        img_np = image_tensor.squeeze(0).cpu().numpy()
    else:
        img_np = np.array(image_tensor)
        if img_np.ndim == 4:
            img_np = img_np[0]

    img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_np)

    buffer = BytesIO()
    pil_img.save(buffer, format="PNG")
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return b64_str, "image/png"


def _base64_to_image_tensor(b64_str: str, mime_type: str = "image/png"):
    img_data = base64.b64decode(b64_str)
    pil_img = Image.open(BytesIO(img_data)).convert("RGB")
    img_np = np.array(pil_img).astype(np.float32) / 255.0

    if torch is not None:
        return torch.from_numpy(img_np).unsqueeze(0)
    else:
        return np.expand_dims(img_np, axis=0)


def _call_gemini_text(api_key: str, model: str, system: str, user_msg: str) -> dict:
    """Call Gemini text API — returns {success, text, error}."""
    import urllib.request
    import urllib.error

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = json.dumps({
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"parts": [{"text": user_msg}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 2048}
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload,
                                  headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return {"success": True, "text": text}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return {"success": False, "error": f"HTTP {e.code}: {body[:300]}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def _call_gemini_vision_text(api_key: str, model: str, system: str, image_b64: str, user_msg: str) -> dict:
    """Call Gemini with image + text — returns {success, text, error}."""
    import urllib.request
    import urllib.error

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = json.dumps({
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/png", "data": image_b64}},
            {"text": user_msg}
        ]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 2048}
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload,
                                  headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return {"success": True, "text": text}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return {"success": False, "error": f"HTTP {e.code}: {body[:300]}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ─── New node ─────────────────────────────────────────────────────────────────

class AionBodyReferenceNode:
    """
    AION - Body Reference 4-Angle Generator

    Takes a face reference image + body physique specifications.
    Uses Gemini to compose a single prompt that generates one 16:9 image
    showing the same person from 4 angles (front/back/left/right) side by side.
    Subject always wears white crop top + white underwear only.
    Face, hair, and skin tone are preserved from the reference image.
    Only body proportions change per your specifications.

    Outputs:
      image   → the generated 16:9 composite image
      log     → execution log
    """

    CATEGORY = "AION"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "log")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gemini_api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Enter your Gemini API key"
                }),
                "api_key_status": ("STRING", {
                    "default": "Not Verified",
                    "multiline": False,
                }),
                "model": (["gemini-3.1-pro-preview", "gemini-3-flash-preview", "gemini-2.5-pro", "gemini-2.5-flash"], {
                "default": "gemini-3.1-pro-preview"
            }),
                "image_model": (IMAGE_MODEL_OPTIONS, {
                    "default": "Nano Banana Pro (gemini-3-pro-image-preview)"
                }),
                "resolution": (RESOLUTION_OPTIONS, {
                    "default": "1K"
                }),
                "top_p": ("FLOAT", {
                    "default": 0.95,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "display": "slider"
                }),
                "brief_text": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Optional art direction notes..."
                }),

                # ── Body physique ──────────────────────────────────────────
                "body_type": (BODY_TYPE_OPTIONS, {"default": "auto"}),
                "bust":      (BUST_OPTIONS,      {"default": "auto"}),
                "waist":     (WAIST_OPTIONS,     {"default": "auto"}),
                "glutes":    (GLUTES_OPTIONS,    {"default": "auto"}),
                "hips":      (HIPS_OPTIONS,      {"default": "auto"}),
                "legs":      (LEGS_OPTIONS,      {"default": "auto"}),
                "shoulders": (SHOULDERS_OPTIONS, {"default": "auto"}),
            },
            "optional": {
                "face_reference": ("IMAGE",),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return True

    def generate(self, gemini_api_key, api_key_status, model, image_model,
                 resolution, top_p, brief_text,
                 body_type, bust, waist, glutes, hips, legs, shoulders,
                 face_reference=None):

        logs = ["=" * 60, "AION - Body Reference 4-Angle Generator", "=" * 60]

        resolved_image_model = _IMAGE_MODEL_MAP.get(image_model, "gemini-3-pro-image-preview")
        if resolution in _PRO_UNSUPPORTED_RESOLUTIONS and resolved_image_model == "gemini-3-pro-image-preview":
            logs.append(f"[WARN] Resolution '{resolution}' not supported by Nano Banana Pro, falling back to 1K")
            resolution = "1K"
        logs.append(f"[INFO] Text model: {model}")
        logs.append(f"[INFO] Image model: {resolved_image_model}")

        if not gemini_api_key or not gemini_api_key.strip():
            logs.append("[ERROR] No Gemini API key provided")
            return self._error_output(logs)

        # ── Collect body specs ────────────────────────────────────────────
        body_specs = {
            "body_type": body_type,
            "bust": bust,
            "waist": waist,
            "glutes": glutes,
            "hips": hips,
            "legs": legs,
            "shoulders": shoulders,
        }
        active = {k: v for k, v in body_specs.items() if v and v != "auto"}
        logs.append(f"[INFO] Body specs active: {len(active)}")
        for k, v in active.items():
            logs.append(f"  {k}: {v}")

        brief = brief_text.strip() if brief_text else ""

        # ── Step 1: Compose prompt (with or without face reference) ───────
        logs.append("-" * 40)

        body_desc = "\n".join([f"- {k}: {v}" for k, v in body_specs.items() if v and v != "auto"])
        if not body_desc:
            body_desc = "- All body attributes: auto (system decides)"

        user_msg = (
            f"Generate a prompt for a 16:9 composite image showing the subject from 4 angles.\n\n"
            f"BODY PHYSIQUE SPECIFICATIONS:\n{body_desc}\n"
            + (f"\nADDITIONAL DIRECTION:\n{brief}" if brief else "")
        )

        has_face = face_reference is not None

        if has_face:
            logs.append("[STEP 1] Face reference image provided — composing prompt with face analysis...")
            face_b64, _ = _image_to_base64(face_reference)
            user_msg_face = (
                "This is the face reference image of the subject. "
                "Preserve their exact facial features, hair, and skin tone in your prompt. "
                "Then incorporate these body specifications:\n\n"
                f"BODY PHYSIQUE SPECIFICATIONS:\n{body_desc}\n"
                + (f"\nADDITIONAL DIRECTION:\n{brief}" if brief else "")
            )
            result = _call_gemini_vision_text(
                api_key=gemini_api_key.strip(),
                model=model,
                system=_BODY_SYSTEM_PROMPT,
                image_b64=face_b64,
                user_msg=user_msg_face
            )
        else:
            logs.append("[STEP 1] No face reference — composing prompt from body specs only...")
            result = _call_gemini_text(
                api_key=gemini_api_key.strip(),
                model=model,
                system=_BODY_SYSTEM_PROMPT,
                user_msg=user_msg
            )

        if not result["success"]:
            logs.append(f"[ERROR] Prompt composition failed: {result['error']}")
            return self._error_output(logs)

        composed_prompt = result["text"].strip()
        logs.append("[STEP 1] Prompt composed OK")
        logs.append(f"[PROMPT] {composed_prompt}")

        # ── Step 2: Generate image with Nano Banana Pro ───────────────────
        logs.append("-" * 40)
        logs.append("[STEP 2] Generating 16:9 composite image...")

        face_images_for_gen = []
        if has_face:
            face_b64, face_mime = _image_to_base64(face_reference)
            face_images_for_gen = [{"slot": "full_face", "data": face_b64, "mime_type": face_mime}]

        gen_result = generate_face_image(
            api_key=gemini_api_key.strip(),
            prompt=composed_prompt,
            aspect_ratio="16:9",
            resolution=resolution,
            top_p=top_p,
            reference_images=face_images_for_gen if has_face else None,
            image_model=resolved_image_model
        )
        logs.extend(gen_result.get("logs", []))

        if not gen_result["success"]:
            logs.append(f"[ERROR] Image generation failed: {gen_result.get('error', 'Unknown')}")
            return self._error_output(logs)

        image_tensor = _base64_to_image_tensor(gen_result["image_base64"], gen_result["mime_type"])

        logs.append("=" * 60)
        logs.append("[SUCCESS] 16:9 4-angle body composite generated successfully")
        logs.append("=" * 60)

        return (image_tensor, "\n".join(logs))

    def _error_output(self, logs: list):
        logs.append("=" * 60)
        logs.append("[FAILED] Generation did not complete")
        logs.append("=" * 60)

        if torch is not None:
            blank = torch.zeros(1, 64, 64, 3)
        else:
            blank = np.zeros((1, 64, 64, 3), dtype=np.float32)

        return (blank, "\n".join(logs))


# ─── Keep original nodes ──────────────────────────────────────────────────────

from .nodes_original import (
    AionThetaNode,
    AionFluxPrompterNode,
    AionFusionNode,
)

class AionBodyFluxPrompterNode:
    """
    AION - Body Reference Flux Prompter

    Same as AionBodyReferenceNode but outputs a text prompt
    instead of generating an image. Connect the output to
    CLIPTextEncode -> FLUX.1 Klein sampler.
    """

    CATEGORY = "AION"
    FUNCTION = "compose"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("flux_prompt", "log")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gemini_api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Enter your Gemini API key"
                }),
                "model": (["gemini-3.1-pro-preview", "gemini-3-flash-preview", "gemini-2.5-pro", "gemini-2.5-flash"], {
                "default": "gemini-2.5-flash"
                }),
                "brief_text": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Optional art direction notes..."
                }),
                "body_type": (BODY_TYPE_OPTIONS, {"default": "auto"}),
                "bust":      (BUST_OPTIONS,      {"default": "auto"}),
                "waist":     (WAIST_OPTIONS,     {"default": "auto"}),
                "glutes":    (GLUTES_OPTIONS,    {"default": "auto"}),
                "hips":      (HIPS_OPTIONS,      {"default": "auto"}),
                "legs":      (LEGS_OPTIONS,      {"default": "auto"}),
                "shoulders": (SHOULDERS_OPTIONS, {"default": "auto"}),
            },
            "optional": {
                "face_reference": ("IMAGE",),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return True

    def compose(self, gemini_api_key, model, brief_text,
                body_type, bust, waist, glutes, hips, legs, shoulders,
                face_reference=None):

        logs = ["=" * 60, "AION - Body Reference Flux Prompter", "=" * 60]
        logs.append(f"[INFO] Model: {model}")

        if not gemini_api_key or not gemini_api_key.strip():
            logs.append("[ERROR] No Gemini API key provided")
            return ("", "\n".join(logs))

        body_specs = {
            "body_type": body_type, "bust": bust, "waist": waist,
            "glutes": glutes, "hips": hips, "legs": legs, "shoulders": shoulders,
        }
        active = {k: v for k, v in body_specs.items() if v and v != "auto"}
        logs.append(f"[INFO] Body specs: {len(active)} active")
        for k, v in active.items():
            logs.append(f"  {k}: {v}")

        brief = brief_text.strip() if brief_text else ""
        body_desc = "\n".join([f"- {k}: {v}" for k, v in body_specs.items() if v and v != "auto"]) or "- All: auto"

        flux_system = """You are a FLUX.1 Klein prompt composer specialized in full-body fashion photography.

Generate a single natural-language prompt in English for FLUX.1 Klein.

RULES:
- Output the prompt ONLY — no commentary, no explanation
- The image shows the subject from 4 angles (front, back, left, right) arranged side by side in one 16:9 scene
- Subject wears ONLY: white form-fitting crop top + white underwear/panties
- Pure white #FFFFFF studio background, high-key professional lighting
- Photorealistic, editorial fashion photography style
- If face reference is provided, preserve exact facial features, hair, and skin tone
- Describe body proportions naturally woven into the narrative
- If bust or glutes contain "exaggerated", "hyper", or "massive" — describe them explicitly as dramatically oversized fantasy proportions
- Start with: "A professional 16:9 studio photography composite showing the same woman from four angles (front view, back view, left side profile, right side profile) arranged side by side on a pure white background,"
"""

        user_msg = (
            f"Generate a FLUX.1 Klein prompt for this subject.\n\n"
            f"BODY PHYSIQUE:\n{body_desc}\n"
            + (f"\nADDITIONAL DIRECTION:\n{brief}" if brief else "")
        )

        has_face = face_reference is not None

        if has_face:
            logs.append("[STEP 1] Face reference provided — analyzing with Gemini Vision...")
            face_b64, _ = _image_to_base64(face_reference)
            result = _call_gemini_vision_text(
                api_key=gemini_api_key.strip(),
                model=model,
                system=flux_system,
                image_b64=face_b64,
                user_msg="This is the face reference. Preserve exact face, hair and skin tone. " + user_msg
            )
        else:
            logs.append("[STEP 1] No face reference — composing from body specs only...")
            result = _call_gemini_text(
                api_key=gemini_api_key.strip(),
                model=model,
                system=flux_system,
                user_msg=user_msg
            )

        if not result["success"]:
            logs.append(f"[ERROR] {result['error']}")
            return ("", "\n".join(logs))

        flux_prompt = result["text"].strip()
        logs.append("[SUCCESS] Flux prompt generated")
        logs.append(f"[PROMPT] {flux_prompt}")
        logs.append("=" * 60)

        return (flux_prompt, "\n".join(logs))

# ─── Registration ─────────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "AionThetaNode": AionThetaNode,
    "AionFluxPrompterNode": AionFluxPrompterNode,
    "AionFusionNode": AionFusionNode,
    "AionBodyReferenceNode": AionBodyReferenceNode,
    "AionBodyFluxPrompterNode": AionBodyFluxPrompterNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AionThetaNode": "AION - Gemini Portrait Master Generator",
    "AionFluxPrompterNode": "AION - Portrait Master Prompter",
    "AionFusionNode": "AION - Portrait Master Fusion",
    "AionBodyReferenceNode": "AION - Body Reference 4-Angle Generator",
    "AionBodyFluxPrompterNode": "AION - Body Flux Prompter",
}
