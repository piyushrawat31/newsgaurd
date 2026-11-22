"""Feature extraction, representations, and caching for vision, text, and forensic models.

Inputs: image filepaths, headline text strings, training splits
Outputs: pooled 2048-D ResNet-50 vectors, 49x2048 patch tokens, 768-D DistilBERT [CLS] vectors, 128-D TF-IDF SVD and PCA projections
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from transformers import DistilBertConfig, DistilBertModel, AutoTokenizer

from ng.utils import get_device

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ResNet50FeatureExtractor(torch.nn.Module):
    """Frozen ResNet-50 backbone extracting 2048-D pooled vector and 49 patch tokens."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool

        # Freeze all backbone weights
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through ResNet-50.

        Args:
            x: Input tensor of shape (B, 3, 224, 224).

        Returns:
            tuple: (pooled_vec [B, 2048], patch_tokens [B, 49, 2048])
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        fmap = self.layer4(x)  # (B, 2048, 7, 7)

        # Pooled vector: (B, 2048)
        pooled = self.avgpool(fmap)
        pooled = torch.flatten(pooled, 1)

        # Patch tokens: (B, 49, 2048)
        b, c, h, w = fmap.shape
        patches = fmap.view(b, c, h * w).permute(0, 2, 1)

        return pooled, patches


def get_resnet50_extractor(device: torch.device) -> ResNet50FeatureExtractor:
    """Instantiate frozen ResNet-50 backbone respecting NG_OFFLINE flag.

    Args:
        device: PyTorch compute device.

    Returns:
        ResNet50FeatureExtractor: Model moved to device and set to eval mode.
    """
    offline = os.environ.get("NG_OFFLINE", "0") == "1"
    try:
        model = ResNet50FeatureExtractor(pretrained=not offline)
    except Exception:
        # Fallback to random weights if offline or download fails
        model = ResNet50FeatureExtractor(pretrained=False)
    model.to(device)
    model.eval()
    return model


def image_features(
    paths: List[str | Path],
    batch_size: int = 16,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 2048-D pooled vectors and 49x2048 patch tokens for a list of images.

    Args:
        paths: List of image paths.
        batch_size: Batch size for inference.
        device: PyTorch device. If None, auto-detected.

    Returns:
        tuple: (vecs [N, 2048] float16, patches [N, 49, 2048] float16)
    """
    dev = device if device is not None else get_device("auto")
    model = get_resnet50_extractor(dev)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    all_vecs = []
    all_patches = []

    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i : i + batch_size]
        tensors = []
        for p in batch_paths:
            try:
                with Image.open(p) as img:
                    tensors.append(transform(img.convert("RGB")))
            except Exception:
                tensors.append(torch.zeros((3, 224, 224), dtype=torch.float32))

        batch_t = torch.stack(tensors, dim=0).to(dev)
        with torch.no_grad():
            vec, patches = model(batch_t)
            all_vecs.append(vec.cpu().to(torch.float16).numpy())
            all_patches.append(patches.cpu().to(torch.float16).numpy())

        if (i + len(batch_paths)) % 2000 < batch_size or (i + len(batch_paths)) == len(paths):
            print(f"  [ResNet-50] Processed {min(i + len(batch_paths), len(paths))}/{len(paths)} images...", flush=True)

    vec_out = np.concatenate(all_vecs, axis=0) if all_vecs else np.zeros((0, 2048), dtype=np.float16)
    patches_out = np.concatenate(all_patches, axis=0) if all_patches else np.zeros((0, 49, 2048), dtype=np.float16)
    return vec_out, patches_out


def text_features_distilbert(
    titles: List[str],
    device: Optional[torch.device] = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract 768-D [CLS] representation using DistilBERT with safe mini-batching.

    Args:
        titles: List of headline strings.
        device: PyTorch compute device.
        batch_size: Mini-batch size for forward inference (default 64).

    Returns:
        np.ndarray: float32 array of shape (N, 768).
    """
    if not titles:
        return np.zeros((0, 768), dtype=np.float32)

    dev = device if device is not None else get_device("auto")
    offline = os.environ.get("NG_OFFLINE", "0") == "1"

    try:
        if offline:
            raise RuntimeError("NG_OFFLINE enabled; using offline config")
        try:
            tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)
            model = DistilBertModel.from_pretrained("distilbert-base-uncased", local_files_only=True).to(dev)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            model = DistilBertModel.from_pretrained("distilbert-base-uncased").to(dev)
    except Exception:
        # Offline fallback: construct randomized lightweight DistilBERT architecture
        cfg = DistilBertConfig(
            vocab_size=30522,
            max_position_embeddings=512,
            dim=768,
            n_heads=12,
            n_layers=2,  # 2 layers for fast offline CPU testing
        )
        model = DistilBertModel(cfg).to(dev)
        # Simple whitespace / hash based tokenizer fallback for offline test determinism
        def offline_tokenize(texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
            input_ids = []
            for t in texts:
                tokens = [abs(hash(w)) % 30000 + 1 for w in t.split()[:46]]
                ids = [101] + tokens + [102]
                pad_len = 48 - len(ids)
                ids += [0] * max(0, pad_len)
                input_ids.append(ids[:48])
            ids_t = torch.tensor(input_ids, dtype=torch.long)
            attn_mask = (ids_t != 0).long()
            return ids_t, attn_mask

        model.eval()
        all_cls = []
        for i in range(0, len(titles), batch_size):
            b_titles = titles[i : i + batch_size]
            ids_t, attn_mask = offline_tokenize(b_titles)
            with torch.no_grad():
                out = model(input_ids=ids_t.to(dev), attention_mask=attn_mask.to(dev))
                cls_repr = out.last_hidden_state[:, 0, :]
                all_cls.append(cls_repr.cpu().to(torch.float32).numpy())
        return np.concatenate(all_cls, axis=0) if all_cls else np.zeros((0, 768), dtype=np.float32)

    model.eval()
    all_cls = []
    for i in range(0, len(titles), batch_size):
        b_titles = titles[i : i + batch_size]
        inputs = tokenizer(
            b_titles,
            max_length=48,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(dev)

        with torch.no_grad():
            out = model(**inputs)
            cls_repr = out.last_hidden_state[:, 0, :]
            all_cls.append(cls_repr.cpu().to(torch.float32).numpy())

    return np.concatenate(all_cls, axis=0) if all_cls else np.zeros((0, 768), dtype=np.float32)


def tfidf_svd_fit(
    train_titles: List[str],
    dim: int = 128,
) -> Tuple[Pipeline, Callable[[List[str]], np.ndarray]]:
    """Fit TF-IDF + Truncated SVD pipeline strictly on train split titles.

    Args:
        train_titles: Training split titles only.
        dim: Target projection dimension (default 128).

    Returns:
        tuple: (fitted_pipeline, transform_function)
    """
    n_components = min(dim, max(1, len(train_titles) - 1))
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, stop_words="english")),
        ("svd", TruncatedSVD(n_components=n_components, random_state=42)),
    ])
    pipe.fit(train_titles)

    def transform(texts: List[str]) -> np.ndarray:
        res = pipe.transform(texts)
        if res.shape[1] < dim:
            # Pad with zeros to exact dim
            pad = np.zeros((res.shape[0], dim - res.shape[1]), dtype=np.float32)
            res = np.hstack([res, pad])
        return res.astype(np.float32)

    return pipe, transform


def pca_fit(
    train_vecs: np.ndarray,
    dim: int = 128,
) -> Tuple[PCA, Callable[[np.ndarray], np.ndarray]]:
    """Fit PCA reduction model strictly on train split image vectors.

    Args:
        train_vecs: Training image vectors of shape (N_train, D).
        dim: Target output dimension (default 128).

    Returns:
        tuple: (fitted_pca, transform_function)
    """
    n_components = min(dim, train_vecs.shape[0] - 1, train_vecs.shape[1])
    n_components = max(1, n_components)
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(train_vecs)

    def transform(vecs: np.ndarray) -> np.ndarray:
        res = pca.transform(vecs)
        if res.shape[1] < dim:
            pad = np.zeros((res.shape[0], dim - res.shape[1]), dtype=np.float32)
            res = np.hstack([res, pad])
        return res.astype(np.float32)

    return pca, transform
