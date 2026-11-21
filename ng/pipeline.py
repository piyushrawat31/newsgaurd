"""NewsGuard inference pipeline coordinating vision, forensics, text, mask, and fusion models.

Single CPU/GPU process turning news headline and image into an explainable
triage verdict with multi-panel visual evidence and signal audits.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import joblib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from transformers import AutoTokenizer, DistilBertModel

from ng.config import load_config
from ng.forensics import ela, forensic_stats
from ng.rules import evaluate_verdict, is_image_blank, is_text_empty
from ng.utils import get_device

LABEL6_NAMES = ["true", "satire", "misleading", "manipulated", "false_conn", "imposter"]


@dataclass
class Result:
    """End-to-end triage inspection result with evidence overlays and latency audit."""
    headline: str
    body: Optional[str]
    label_probs: Dict[str, float]
    p_true: float
    mask_overlay: np.ndarray
    mask_prob: np.ndarray
    attention_overlay: np.ndarray
    ela_image: np.ndarray
    consistency: float
    band: str
    reasons: List[str]
    latencies_ms: Dict[str, float]
    mode: str
    boxes: Optional[List[Tuple[int, int, int, int]]] = None


class Analyzer:
    """Coordinates deep learning and forensic modules into an explainable triage pipeline."""

    def __init__(self, config_path: Optional[str] = None) -> None:
        """Initialize models, weights, and offline fallbacks."""
        self.cfg = load_config(config_path) if config_path else load_config()
        self.device = get_device(self.cfg.get("model", {}).get("device", "auto"))
        self.mode = "baseline mode"

        # Calibration temperature (default 1.0 if not yet fitted)
        temp_val = self.cfg.get("calibration", {}).get("temperature")
        self.temperature = float(temp_val) if temp_val is not None else 1.0

        # Attempt to load transforms and model weights
        self.transforms = None
        transforms_path = Path(self.cfg["paths"]["data_dir"]) / "cache" / "fitted_transforms.joblib"
        if transforms_path.exists():
            try:
                self.transforms = joblib.load(transforms_path)
            except Exception:
                self.transforms = None

        self.unet = None
        self.mlp_head = None
        self.mlp_heads: List[Any] = []
        self.consistency_head = None
        self.cross_fusion = None
        self.resnet_extractor = None
        self.tokenizer = None
        self.distilbert = None

        offline = os.environ.get("NG_OFFLINE", "0") == "1"
        weights_dir = Path(self.cfg["paths"]["weights_dir"])
        unet_weight = weights_dir / "unet_best.pt"
        mlp_weight = weights_dir / "head_mlp.pt"
        consistency_weight = weights_dir / "head_consistency.pt"
        cross_weight = weights_dir / "head_cross.pt"

        if not offline and unet_weight.exists() and mlp_weight.exists():
            try:
                from ng.vision import build_unet
                from ng.fusion import MLPHead, ConsistencyHead, CrossFusion
                from ng.features import get_resnet50_extractor

                # Load U-Net
                self.unet = build_unet(in_channels=7, encoder="resnet34", weights=None)
                unet_ckpt = torch.load(unet_weight, map_location=self.device, weights_only=False)
                self.unet.load_state_dict(unet_ckpt)
                self.unet.to(self.device).eval()

                # Load Canonical MLP Head
                self.mlp_head = MLPHead(in_dim=262, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.3)
                mlp_ckpt = torch.load(mlp_weight, map_location=self.device, weights_only=False)
                self.mlp_head.load_state_dict(mlp_ckpt)
                self.mlp_head.to(self.device).eval()

                # Load 5-Fold Cross-Validation Ensemble if available
                self.mlp_heads = []
                for k in range(5):
                    fold_ckpt_path = weights_dir / f"head_mlp_fold{k}.pt"
                    if fold_ckpt_path.exists():
                        try:
                            f_model = MLPHead(in_dim=262, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.3)
                            f_model.load_state_dict(torch.load(fold_ckpt_path, map_location=self.device, weights_only=False))
                            f_model.to(self.device).eval()
                            self.mlp_heads.append(f_model)
                        except Exception:
                            pass
                if not self.mlp_heads:
                    self.mlp_heads = [self.mlp_head]

                # Load ResNet extractor
                self.resnet_extractor = get_resnet50_extractor(self.device)

                # Load Consistency Head if present
                if consistency_weight.exists():
                    try:
                        self.consistency_head = ConsistencyHead(d_in_img=2048, d_in_txt=768, d=256, dropout=0.0)
                        self.consistency_head.load_state_dict(torch.load(consistency_weight, map_location=self.device, weights_only=False))
                        self.consistency_head.to(self.device).eval()
                    except Exception:
                        self.consistency_head = None

                # Load Cross-Attention Transformer if present
                if cross_weight.exists():
                    try:
                        self.cross_fusion = CrossFusion(d=256, heads=4, layers=2, n6=6, d_txt=768, d_img=2048)
                        self.cross_fusion.load_state_dict(torch.load(cross_weight, map_location=self.device, weights_only=False))
                        self.cross_fusion.to(self.device).eval()
                    except Exception:
                        self.cross_fusion = None

                # Preload DistilBERT for fast offline inference
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)
                    self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased", local_files_only=True).to(self.device).eval()
                except Exception:
                    self.tokenizer = None
                    self.distilbert = None

                self.mode = "full"
            except Exception as e:
                self.mode = "baseline mode"

    def run(
        self,
        headline: str,
        body: Optional[str] = None,
        image: Union[str, Path, Image.Image, np.ndarray] = None,
    ) -> Result:
        """Execute end-to-end multi-modal triage analysis.

        Args:
            headline: Headline text string.
            body: Optional body article text.
            image: Image as filepath, PIL Image, or RGB uint8 numpy array.

        Returns:
            Result: Populated result dataclass with probabilities, overlays, and audit reasons.
        """
        t_start = time.perf_counter()
        latencies: Dict[str, float] = {}

        # Automatic device resilience check (seamless GPU -> CPU fallback on error)
        if self.device.type == "cuda":
            try:
                torch.zeros(1, device=self.device)
            except Exception:
                self.device = torch.device("cpu")
                for mod in [self.unet, self.mlp_head, self.resnet_extractor, self.consistency_head, self.cross_fusion, self.distilbert]:
                    if mod is not None:
                        try:
                            mod.to(self.device)
                        except Exception:
                            pass

        # 1. Image preprocessing and format normalization
        if isinstance(image, (str, Path)):
            pil_img = Image.open(image).convert("RGB")
            img_arr = np.array(pil_img)
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
            img_arr = np.array(pil_img)
        elif isinstance(image, np.ndarray):
            img_arr = image.astype(np.uint8)
            pil_img = Image.fromarray(img_arr)
        else:
            img_arr = np.zeros((224, 224, 3), dtype=np.uint8)
            pil_img = Image.fromarray(img_arr)

        is_blank = is_image_blank(img_arr)
        is_empty = is_text_empty(headline)

        # Handle hard constraints: missing or blank modalities
        if is_blank or is_empty:
            empty_mask = np.zeros((img_arr.shape[0], img_arr.shape[1]), dtype=np.float32)
            empty_overlay = img_arr.copy()
            verdict = evaluate_verdict(
                p_true=0.5,
                edit_area=0.0,
                edit_prob=0.0,
                consistency=0.5,
                is_blank=is_blank,
                is_empty_text=is_empty,
                cfg=self.cfg,
            )
            uniform_probs = {k: 1.0 / 6.0 for k in LABEL6_NAMES}
            latencies["total"] = (time.perf_counter() - t_start) * 1000.0

            return Result(
                headline=headline or "",
                body=body,
                label_probs=uniform_probs,
                p_true=0.5,
                mask_overlay=empty_overlay,
                mask_prob=empty_mask,
                attention_overlay=empty_overlay,
                ela_image=img_arr.copy(),
                consistency=0.5,
                band=verdict.band,
                reasons=verdict.reasons,
                latencies_ms=latencies,
                mode=self.mode,
            )

        # 2. Forensics stage (ELA, SRM, stats)
        t_forensics = time.perf_counter()
        ela_map = ela(img_arr, quality=self.cfg["image"]["ela_quality"], scale=self.cfg["image"]["ela_scale"])
        stats_6d = forensic_stats(img_arr)
        # Create 3-channel displayable ELA image
        ela_u8 = (np.clip(ela_map, 0.0, 1.0) * 255.0).astype(np.uint8)
        ela_display = np.stack([ela_u8, ela_u8, ela_u8], axis=-1)
        latencies["forensics"] = (time.perf_counter() - t_forensics) * 1000.0

        # 3. Vision & Manipulation Mask stage
        t_vision = time.perf_counter()
        h, w = img_arr.shape[:2]
        mask_thr = self.cfg.get("verdict", {}).get("mask_threshold", 0.50)

        if self.mode == "full" and self.unet is not None:
            from ng.forensics import seven_channel
            try:
                seven_t = torch.from_numpy(seven_channel(img_arr, size=384)).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    mask_logits = self.unet(seven_t)
                    mask_prob_raw = torch.sigmoid(mask_logits).squeeze().cpu().numpy()
                mask_prob = cv2.resize(mask_prob_raw, (w, h), interpolation=cv2.INTER_LINEAR)
            except Exception:
                mask_prob = np.clip(ela_map.copy(), 0.0, 1.0).astype(np.float32)
        else:
            # Baseline mode: use normalized ELA map directly as heuristic mask
            mask_prob = np.clip(ela_map.copy(), 0.0, 1.0).astype(np.float32)

        edit_mask = (mask_prob >= mask_thr)
        edit_area = float(edit_mask.mean())
        edit_prob = float(mask_prob[edit_mask].mean()) if edit_mask.any() else 0.0

        # Construct visual mask overlay (red blend over manipulated regions)
        mask_overlay = img_arr.copy()
        mask_rgb = np.zeros_like(img_arr)
        mask_rgb[..., 0] = (mask_prob * 255).astype(np.uint8)  # Red tint
        mask_overlay = cv2.addWeighted(mask_overlay, 0.7, mask_rgb, 0.3, 0)
        latencies["vision"] = (time.perf_counter() - t_vision) * 1000.0

        # 4. Text & Semantic Representation stage
        t_text = time.perf_counter()
        full_text = f"{headline} {body}" if body else headline
        if self.transforms and "tfidf_svd" in self.transforms:
            try:
                t_vec = self.transforms["tfidf_svd"].transform([full_text]).astype(np.float32)
                if t_vec.shape[1] < 128:
                    txt_feat_128 = np.pad(t_vec, ((0, 0), (0, 128 - t_vec.shape[1])))
                else:
                    txt_feat_128 = t_vec[:, :128]
            except Exception:
                txt_feat_128 = np.zeros((1, 128), dtype=np.float32)
        else:
            txt_feat_128 = np.zeros((1, 128), dtype=np.float32)

        # DistilBERT text representation
        txt_cls = None
        if self.tokenizer is not None and self.distilbert is not None:
            try:
                encoded = self.tokenizer([full_text], padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    txt_out = self.distilbert(**encoded)
                    txt_cls = txt_out.last_hidden_state[:, 0, :]
            except Exception:
                txt_cls = None

        # Image Feature Extraction (ResNet-50 pooled vectors and patch tokens)
        resnet_pooled = None
        patch_tokens = None
        if self.resnet_extractor is not None:
            try:
                tf = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                img_t = tf(pil_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    resnet_pooled, patch_tokens = self.resnet_extractor(img_t)
                    resnet_vec = resnet_pooled.cpu().numpy()
            except Exception:
                resnet_vec = np.zeros((1, 2048), dtype=np.float32)
        else:
            resnet_vec = np.zeros((1, 2048), dtype=np.float32)

        # Image PCA vector
        if self.transforms and "pca" in self.transforms:
            try:
                p_vec = self.transforms["pca"].transform(resnet_vec).astype(np.float32)
                if p_vec.shape[1] < 128:
                    img_feat_128 = np.pad(p_vec, ((0, 0), (0, 128 - p_vec.shape[1])))
                else:
                    img_feat_128 = p_vec[:, :128]
            except Exception:
                img_feat_128 = np.zeros((1, 128), dtype=np.float32)
        else:
            img_feat_128 = np.zeros((1, 128), dtype=np.float32)
        latencies["text"] = (time.perf_counter() - t_text) * 1000.0

        # 5. Multimodal Fusion & Consistency stage
        t_fusion = time.perf_counter()
        # Consistency computation
        if self.consistency_head is not None and resnet_pooled is not None and txt_cls is not None:
            try:
                with torch.no_grad():
                    logits_ooc, c_sim = self.consistency_head(resnet_pooled, txt_cls)
                    ooc_prob = torch.softmax(logits_ooc, dim=-1)[0, 1].item()
                    consistency = float(np.clip(1.0 - ooc_prob, 0.05, 0.95))
            except Exception:
                norm_img = img_feat_128 / (np.linalg.norm(img_feat_128) + 1e-7)
                norm_txt = txt_feat_128 / (np.linalg.norm(txt_feat_128) + 1e-7)
                cos_sim = float(np.dot(norm_img, norm_txt.T).squeeze())
                consistency = float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))
        else:
            norm_img = img_feat_128 / (np.linalg.norm(img_feat_128) + 1e-7)
            norm_txt = txt_feat_128 / (np.linalg.norm(txt_feat_128) + 1e-7)
            cos_sim = float(np.dot(norm_img, norm_txt.T).squeeze())
            consistency = float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))

        # Multimodal feature: 128 PCA + 128 SVD + 6 stats = 262-D
        feat_262 = np.concatenate([img_feat_128.squeeze(), txt_feat_128.squeeze(), stats_6d]).reshape(1, 262)

        if (self.mlp_heads or self.mlp_head is not None) and self.mode == "full":
            try:
                models_to_run = self.mlp_heads if self.mlp_heads else [self.mlp_head]
                all_probs6 = []
                all_probs2 = []
                with torch.no_grad():
                    t_feat = torch.from_numpy(feat_262).to(self.device)
                    for m in models_to_run:
                        l6, l2 = m(t_feat)
                        p6 = F.softmax(l6 / max(1e-4, self.temperature), dim=-1).squeeze().cpu().numpy()
                        p2 = F.softmax(l2 / max(1e-4, self.temperature), dim=-1).squeeze().cpu().numpy()
                        all_probs6.append(p6)
                        all_probs2.append(p2)

                probs6 = np.mean(all_probs6, axis=0)
                probs2 = np.mean(all_probs2, axis=0)

                p_true_2way = float(probs2[1])
                p_true_6way = float(probs6[0])
                other_6_mean = float(np.mean(probs6[1:]))
                p_true_from_6 = p_true_6way / (p_true_6way + other_6_mean + 1e-7)

                base_p = 0.65 * p_true_2way + 0.35 * p_true_from_6

                # Hierarchical Alignment Guardrail:
                # If cross-modal consistency is high (>= 0.70) AND photo is clean (edit_area <= 0.03):
                # Genuine news photo with matching headline receives positive credibility support
                if consistency >= 0.70 and edit_area <= 0.03:
                    align_boost = min(0.35, (consistency - 0.70) * 1.2)
                    base_p = min(0.98, base_p + align_boost)
                    # If satire / meme head was elevated due to background conference slogans, redistribute excess to true news
                    if probs6[1] > 0.25:
                        excess = (probs6[1] - 0.15) * 0.6
                        probs6[1] -= excess
                        probs6[0] += excess

                # If cross-modal consistency is low (out-of-context / mismatched pair), heavily penalize genuine probability
                if consistency < 0.50:
                    base_p = base_p * max(0.05, (consistency / 0.50) ** 1.5)
                # If vision model detected significant manipulation edits, penalize p_true
                if edit_area > 0.05 and edit_prob > 0.5:
                    base_p = base_p * (1.0 - min(edit_area * 1.5, 0.7))
                p_true = float(np.clip(base_p, 0.01, 0.99))
            except Exception:
                p_true = float(np.clip(0.5 + 0.3 * (consistency - 0.5) - 0.4 * edit_area, 0.05, 0.95))
                other_p = (1.0 - p_true) / 5.0
                probs6 = np.array([p_true, other_p, other_p, other_p, other_p, other_p], dtype=np.float32)
        else:
            # Baseline probability heuristic using combined signals
            # Base genuine probability influenced by low edit area and high consistency
            p_true = float(np.clip(0.5 + 0.3 * (consistency - 0.5) - 0.4 * edit_area, 0.05, 0.95))
            # Generate pseudo 6-way distribution with p_true assigned to 'true' (index 0)
            other_p = (1.0 - p_true) / 5.0
            probs6 = np.array([p_true, other_p, other_p, other_p, other_p, other_p], dtype=np.float32)

        label_probs = {LABEL6_NAMES[i]: float(probs6[i]) for i in range(6)}

        # Attention overlay: generate spatial attention map upsampled onto original image
        att_grid = None
        if self.cross_fusion is not None and txt_cls is not None and patch_tokens is not None:
            try:
                with torch.no_grad():
                    _, _, att_weights = self.cross_fusion(txt_cls, patch_tokens)
                    if att_weights is not None:
                        att_grid = att_weights[0, 0].view(7, 7).cpu().numpy()
            except Exception:
                att_grid = None

        if att_grid is None:
            att_grid = np.ones((7, 7), dtype=np.float32)
            att_grid[2:5, 2:5] = 2.0

        att_grid = att_grid / (att_grid.sum() + 1e-7)
        att_map = cv2.resize(att_grid, (w, h), interpolation=cv2.INTER_CUBIC)
        att_map = (att_map - att_map.min()) / (att_map.max() - att_map.min() + 1e-7)
        heatmap = cv2.applyColorMap((att_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        attention_overlay = cv2.addWeighted(img_arr, 0.6, heatmap_rgb, 0.4, 0)
        latencies["fusion"] = (time.perf_counter() - t_fusion) * 1000.0

        # 6. Verdict rules & reasons evaluation
        t_rules = time.perf_counter()
        verdict = evaluate_verdict(
            p_true=p_true,
            edit_area=edit_area,
            edit_prob=edit_prob,
            consistency=consistency,
            is_blank=False,
            is_empty_text=False,
            cfg=self.cfg,
        )
        latencies["rules"] = (time.perf_counter() - t_rules) * 1000.0
        latencies["total"] = (time.perf_counter() - t_start) * 1000.0

        return Result(
            headline=headline,
            body=body,
            label_probs=label_probs,
            p_true=p_true,
            mask_overlay=mask_overlay,
            mask_prob=mask_prob,
            attention_overlay=attention_overlay,
            ela_image=ela_display,
            consistency=consistency,
            band=verdict.band,
            reasons=verdict.reasons,
            latencies_ms=latencies,
            mode=self.mode,
        )

    analyze = run
