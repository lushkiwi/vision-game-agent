"""Prompt layer: frame + scratchpad + schema instructions → chat messages."""

from .builder import SYSTEM_PROMPT, build_prompt, image_to_b64

__all__ = ["SYSTEM_PROMPT", "build_prompt", "image_to_b64"]
