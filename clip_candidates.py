"""Experiment 010C: frozen CLIP ViT-B/16 features for each proposed object."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from semantics import ALIASES, CONCEPTS, GROUPS

MODEL_ID = "openai/clip-vit-base-patch16"
REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
WEIGHT_SHA256 = "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0"
IMAGE_DIM = 512


def attribute_prompts(vocabulary):
    """Use only concepts attested in fitting captions, in a checkpoint-stable order."""
    observed = {ALIASES.get(word) for word in vocabulary}
    concepts = [concept for concept in CONCEPTS if concept in observed]
    shapes = set(GROUPS[1].split())
    materials = set(GROUPS[3].split())
    prompts = []
    for name in concepts:
        if name in shapes:
            prompts.append(f"a 3D rendering of the {name}")
        elif name in materials:
            prompts.append(f"a 3D object made of {name}")
        else:
            prompts.append(f"a 3D rendering of the {name} object")
    return concepts, prompts


class CandidateCLIP:
    @torch.inference_mode()
    def __init__(self, vocabulary, device, batch_size):
        import transformers
        from transformers import AutoTokenizer, CLIPModel

        self.device = device
        self.batch_size = batch_size
        self.concepts, self.prompts = attribute_prompts(vocabulary)
        self.feature_dim = IMAGE_DIM + len(self.prompts)
        local = os.environ.get("SCENE_CLIP_DIR")
        if local:
            weights = Path(local) / "pytorch_model.bin"
            with weights.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != WEIGHT_SHA256:
                raise ValueError(f"{weights} does not match the pinned OpenAI ViT-B/16 weights")
        source = local or MODEL_ID
        load = {"local_files_only": True} if local else {"revision": REVISION}
        tokenizer = AutoTokenizer.from_pretrained(source, **load)
        with torch.random.fork_rng(devices=[]):
            model = CLIPModel.from_pretrained(
                source, **load, attn_implementation="eager", use_safetensors=False
            )
        config = model.config.vision_config
        if (config.image_size, config.patch_size, config.hidden_size, model.config.projection_dim) != (
            224,
            16,
            768,
            IMAGE_DIM,
        ):
            raise ValueError("Experiment C requires OpenAI CLIP ViT-B/16 at 224 px with a 512-D projection")
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        model.eval().requires_grad_(False).to(device=device, dtype=self.dtype)
        self.text = torch.empty((0, IMAGE_DIM), device=device)
        if self.prompts:
            inputs = tokenizer(self.prompts, padding=True, return_tensors="pt").to(device)
            pooled = model.text_model(**inputs).pooler_output
            self.text = F.normalize(model.text_projection(pooled).float(), dim=-1)
        self.vision = model.vision_model
        self.project = model.visual_projection
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
        self.metadata = dict(
            model_id=MODEL_ID,
            expected_revision=REVISION,
            weight_sha256=WEIGHT_SHA256,
            source="local_directory" if local else "pinned_hub_snapshot",
            transformers_version=transformers.__version__,
            encoder_dtype=str(self.dtype),
            candidate_batch=batch_size,
            image_dim=IMAGE_DIM,
            feature_dim=self.feature_dim,
            concepts=self.concepts,
            prompts=self.prompts,
            frozen=True,
            crop="009 RGB + silhouette on CLIP mean background, bicubic 224px",
        )

    @torch.inference_mode()
    def encode(self, patches, mirrored):
        rgba = torch.as_tensor(np.stack(patches), device=self.device).float().div_(255)
        image = self.mean + rgba[:, 3:] * (rgba[:, :3] - self.mean)
        image = F.interpolate(image, (224, 224), mode="bicubic", align_corners=False, antialias=True)
        image = ((image.clamp_(0, 1) - self.mean) / self.std).to(self.dtype)
        views = (image, image.flip((-1,))) if mirrored else (image,)
        result = []
        for view in views:
            pooled = self.vision(pixel_values=view).pooler_output
            visual = F.normalize(self.project(pooled).float(), dim=-1)
            cosine = visual @ self.text.T
            encoded = torch.cat((visual, cosine), dim=-1)
            if not encoded.isfinite().all():
                raise ValueError("Non-finite CLIP candidate features")
            result.append(encoded.half().cpu().numpy())
        return np.stack(result)

    def cache(self, scenes, split):
        """Encode each candidate once per orientation, regardless of its number of captions/layouts."""
        mirrored = split == "train"
        cache = [
            np.empty((1 + int(mirrored), len(scene.patches), self.feature_dim), np.float16)
            for scene in scenes
        ]
        patches, positions = [], []

        def flush():
            encoded = self.encode(patches, mirrored)
            for i, (scene_id, candidate_id) in enumerate(positions):
                cache[scene_id][:, candidate_id] = encoded[:, i]
            patches.clear()
            positions.clear()

        total = sum(len(s.patches) for s in scenes)
        print(f"{split}: caching CLIP for {total} candidates ({1 + int(mirrored)} views)", flush=True)
        for scene_id, scene in enumerate(scenes):
            for candidate_id, patch in enumerate(scene.patches):
                patches.append(patch)
                positions.append((scene_id, candidate_id))
                if len(patches) == self.batch_size:
                    flush()
        if patches:
            flush()
        return cache
