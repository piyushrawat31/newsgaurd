from pathlib import Path
import pytest
import torch

from ng.fusion import MLPHead, ConsistencyHead, CrossFusion


def test_mlp_head_forward_shapes():
    # 1. Standard 262-D baseline features
    model = MLPHead(in_dim=262, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.3)
    model.eval()

    x = torch.randn(4, 262)
    with torch.no_grad():
        out6, out2 = model(x)

    assert out6.shape == (4, 6)
    assert out2.shape == (4, 2)

    # 2. 2822-D full features
    model_large = MLPHead(in_dim=2822, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.3)
    model_large.eval()
    x_large = torch.randn(2, 2822)
    with torch.no_grad():
        out6_l, out2_l = model_large(x_large)

    assert out6_l.shape == (2, 6)
    assert out2_l.shape == (2, 2)


def test_consistency_head_forward_shapes_and_values():
    model = ConsistencyHead(d_in_img=2048, d_in_txt=768, d=256)
    model.eval()

    img_feat = torch.randn(4, 2048)
    txt_feat = torch.randn(4, 768)

    with torch.no_grad():
        logits_ooc, cosine_sim = model(img_feat, txt_feat)

    assert logits_ooc.shape == (4, 2)
    assert cosine_sim.shape == (4,)
    # Cosine similarity must be strictly bounded in [-1.0, 1.0]
    assert (cosine_sim >= -1.0001).all()
    assert (cosine_sim <= 1.0001).all()


def test_cross_fusion_output_shapes_and_attention_sum():
    model = CrossFusion(d=256, heads=4, layers=2, n6=6, d_txt=768, d_img=2048)
    model.eval()

    cls_txt = torch.randn(2, 768)
    patches = torch.randn(2, 49, 2048)

    with torch.no_grad():
        out6, out_ooc, w = model(cls_txt, patches)

    assert out6.shape == (2, 6)
    assert out_ooc.shape == (2, 2)
    assert w.shape == (2, 1, 49)

    # Attention weights over 49 patches must sum to 1.0
    w_sum = w.sum(dim=-1)
    expected_sum = torch.ones(2, 1)
    assert torch.allclose(w_sum, expected_sum, atol=1e-5), f"Attention weights do not sum to 1: {w_sum}"
