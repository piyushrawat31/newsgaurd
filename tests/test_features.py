from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ng.features import (
    image_features,
    text_features_distilbert,
    tfidf_svd_fit,
    pca_fit,
)


def test_image_features_shapes_and_types(tmp_path: Path):
    # Create 3 dummy RGB images
    img_paths = []
    for i in range(3):
        p = tmp_path / f"img_{i}.png"
        Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)).save(p)
        img_paths.append(str(p))

    vecs, patches = image_features(img_paths, batch_size=2)

    # vecs: [N, 2048] float16
    assert vecs.shape == (3, 2048)
    assert vecs.dtype == np.float16

    # patches: [N, 49, 2048] float16
    assert patches.shape == (3, 49, 2048)
    assert patches.dtype == np.float16


def test_text_features_distilbert():
    titles = [
        "Breaking discovery in astronomy",
        "Local baker wins sourdough championship",
        "City council replaces alarms with smooth jazz",
    ]
    cls_embs = text_features_distilbert(titles)

    # cls: [N, 768] float32
    assert cls_embs.shape == (3, 768)
    assert cls_embs.dtype == np.float32


def test_tfidf_svd_fit_on_train_only():
    train_titles = [
        "ancient roman bridge discovered",
        "quantum computing breakthrough announced",
        "astronomers observe magnetic flare",
    ]
    test_titles = [
        "completely unseen zebra alien spaceship",
    ]

    model, transform_fn = tfidf_svd_fit(train_titles, dim=16)

    # Vocabulary should only contain tokens from train_titles
    vocab = model.named_steps["tfidf"].vocabulary_
    assert "bridge" in vocab or "roman" in vocab
    assert "alien" not in vocab
    assert "spaceship" not in vocab

    # Transform both
    train_feats = transform_fn(train_titles)
    test_feats = transform_fn(test_titles)

    assert train_feats.shape == (3, 16)
    assert test_feats.shape == (1, 16)


def test_pca_fit_on_train_only():
    rng = np.random.RandomState(42)
    train_vecs = rng.randn(10, 64).astype(np.float32)
    test_vecs = rng.randn(4, 64).astype(np.float32)

    pca_model, transform_fn = pca_fit(train_vecs, dim=8)

    train_pca = transform_fn(train_vecs)
    test_pca = transform_fn(test_vecs)

    assert train_pca.shape == (10, 8)
    assert test_pca.shape == (4, 8)
