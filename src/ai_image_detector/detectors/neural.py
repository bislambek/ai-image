"""Layer 3 detector: unified wrapper for open-weight Hugging Face AI image detectors.

Wraps four verified open-weight vision classifiers spanning 2024 to late 2026:
  1. swin_legacy  -> umm-maybe/AI-image-detector (2024-01 Swin generalist baseline)
  2. swin_sdxl    -> Organika/sdxl-detector (2024-09 Swin SDXL-era detector)
  3. siglip_2025  -> Ateeqq/ai-vs-human-image-detector (2025-12 SigLIP detector)
  4. swinv2_2026  -> haywoodsloan/ai-image-detector-deploy (2026-08 SwinV2 detector)
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification

AI_POSITIVE_TOKENS = ("artificial", "fake", "ai", "generated", "synthetic")


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and configuration for a pretrained open-weight detector."""

    key: str
    repo_id: str
    architecture: str
    release_era: str
    rationale: str


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="swin_legacy",
        repo_id="umm-maybe/AI-image-detector",
        architecture="SwinForImageClassification",
        release_era="2024-01",
        rationale="Widely cited legacy generalist baseline included to measure cross-era generalization gaps.",
    ),
    ModelSpec(
        key="swin_sdxl",
        repo_id="Organika/sdxl-detector",
        architecture="SwinForImageClassification",
        release_era="2024-09",
        rationale="Mid-era Swin classifier fine-tuned on SDXL and real photographs.",
    ),
    ModelSpec(
        key="siglip_2025",
        repo_id="Ateeqq/ai-vs-human-image-detector",
        architecture="SiglipForImageClassification",
        release_era="2025-12",
        rationale="Modern SigLIP vision-language backbone trained for contemporary AI-vs-human detection.",
    ),
    ModelSpec(
        key="swinv2_2026",
        repo_id="haywoodsloan/ai-image-detector-deploy",
        architecture="Swinv2ForImageClassification",
        release_era="2026-08",
        rationale="Contemporary 2026 SwinV2 deployment detector targeting recent generative architectures.",
    ),
)


def resolve_ai_label_index(id2label: Dict[int, str] | Dict[str, str]) -> int:
    """Identify the class logit index corresponding to AI-generated / fake images."""
    for idx_raw, label in id2label.items():
        low = str(label).strip().lower()
        if any(tok == low or tok in low for tok in AI_POSITIVE_TOKENS):
            return int(idx_raw)
    raise ValueError(f"Could not infer AI-positive class index from id2label={id2label}")


class NeuralDetector:
    """Single pretrained Hugging Face image-classification detector."""

    def __init__(self, spec: ModelSpec, device: str | None = None) -> None:
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(spec.repo_id)
        self.model = AutoModelForImageClassification.from_pretrained(spec.repo_id)
        self.model.to(self.device)
        self.model.eval()
        self.ai_index = resolve_ai_label_index(self.model.config.id2label)

    def predict_proba_batch(
        self, images: Sequence[Image.Image], batch_size: int = 32, show_progress: bool = False
    ) -> tuple[List[float], List[float]]:
        """Run batched inference and return (p_ai list, per-image latency_ms list)."""
        probs_all: List[float] = []
        latencies_ms: List[float] = []

        use_cuda = self.device.startswith("cuda")
        starts = range(0, len(images), batch_size)
        iterator = tqdm(starts, desc=f"Infer {self.spec.key} ({self.device})") if show_progress else starts

        for start in iterator:
            batch = [img.convert("RGB") for img in images[start : start + batch_size]]
            t0 = time.perf_counter()
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device, non_blocking=use_cuda) for k, v in inputs.items()}
            with torch.inference_mode():
                if use_cuda:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = self.model(**inputs)
                else:
                    outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits.float(), dim=-1)[:, self.ai_index]
                if use_cuda:
                    torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / float(len(batch))
            probs_all.extend(float(x) for x in probs.detach().cpu().tolist())
            latencies_ms.extend(per_item_ms for _ in batch)

        return probs_all, latencies_ms

    def predict_single(self, image: Image.Image) -> tuple[float, float]:
        """Predict AI probability and latency (ms) for a single image."""
        probs, lats = self.predict_proba_batch([image], batch_size=1)
        return probs[0], lats[0]

    def unload(self) -> None:
        """Release model weights and GPU memory."""
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
