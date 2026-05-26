"""
ComfyUI_AION_BodyRef

Extends the original AION Portrait Master system with:
  - AION - Body Reference 4-Angle Generator

  Takes a face reference image + body physique specs and generates
  a single 16:9 image showing the same person from 4 angles simultaneously.
  Subject always wears white crop top + white underwear.
  Powered by Gemini API (text + Nano Banana Pro image generation).

Includes all original AION nodes:
  - AION - Gemini Portrait Master Generator
  - AION - Portrait Master Prompter
  - AION - Portrait Master Fusion

Installation
------------
Copy the ComfyUI_AION_BodyRef/ folder into:
    ComfyUI/custom_nodes/ComfyUI_AION_BodyRef/

Restart ComfyUI. All nodes appear under the AION category.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
