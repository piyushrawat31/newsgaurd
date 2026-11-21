"""Multimodal fusion models: Cross-attention transformer and fusion heads."""

from __future__ import annotations
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPHead(nn.Module):
    """Multimodal MLP classification head with dual 6-way and 2-way outputs."""

    def __init__(
        self,
        in_dim: int = 262,
        hidden: Tuple[int, ...] = (512, 256, 128),
        n6: int = 6,
        n2: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n6 = n6
        self.n2 = n2

        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h

        self.backbone = nn.Sequential(*layers)
        self.head6 = nn.Linear(prev, n6)
        self.head2 = nn.Linear(prev, n2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, in_dim).

        Returns:
            tuple: (logits_6way [B, n6], logits_2way [B, n2])
        """
        feat = self.backbone(x)
        return self.head6(feat), self.head2(feat)


class ConsistencyHead(nn.Module):
    """Out-of-context cross-modal consistency projection head."""

    def __init__(
        self,
        d_in_img: int = 2048,
        d_in_txt: int = 768,
        d: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.d = d
        self.img_proj = nn.Sequential(
            nn.Linear(d_in_img, d),
            nn.LayerNorm(d),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(d_in_txt, d),
            nn.LayerNorm(d),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d, 2),
        )

    def forward(self, img_feat: torch.Tensor, txt_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute consistency representation and out-of-context logits.

        Args:
            img_feat: Pooled image feature tensor of shape (B, d_in_img).
            txt_feat: Text [CLS] feature tensor of shape (B, d_in_txt).

        Returns:
            tuple: (logits_ooc [B, 2], cosine_similarity [B])
        """
        z_img = F.normalize(self.img_proj(img_feat), p=2, dim=-1)
        z_txt = F.normalize(self.txt_proj(txt_feat), p=2, dim=-1)
        cosine_sim = (z_img * z_txt).sum(dim=-1)
        z_cat = torch.cat([z_img, z_txt], dim=-1)
        logits_ooc = self.classifier(z_cat)
        return logits_ooc, cosine_sim


class CrossFusion(nn.Module):
    """Cross-attention transformer fusing text [CLS] query with 49 image patch tokens."""

    def __init__(
        self,
        d: int = 256,
        heads: int = 4,
        layers: int = 2,
        n6: int = 6,
        d_txt: int = 768,
        d_img: int = 2048,
    ) -> None:
        super().__init__()
        self.txt = nn.Linear(d_txt, d)
        self.img = nn.Linear(d_img, d)
        self.pos = nn.Parameter(torch.zeros(1, 49, d))
        self.blocks = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)])
        self.ff = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            for _ in range(layers)
        ])
        self.head6 = nn.Linear(2 * d, n6)
        self.head_ooc = nn.Linear(2 * d, 2)

    def forward(
        self,
        cls_txt: torch.Tensor,
        patches: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            cls_txt: Text representation of shape (B, d_txt).
            patches: Image patch tokens of shape (B, 49, d_img).

        Returns:
            tuple: (logits6 [B, n6], logits_ooc [B, 2], attention_weights [B, 1, 49])
        """
        q = self.txt(cls_txt)[:, None]
        kv = self.img(patches) + self.pos
        w = None
        for att, ff in zip(self.blocks, self.ff):
            a, w = att(q, kv, kv)
            q = q + a
            q = q + ff(q)
        z = torch.cat([q[:, 0], kv.mean(1)], -1)
        return self.head6(z), self.head_ooc(z), w
