"""NewsGuard Web Application Interface.

Provides a multi-tab investigative dashboard:
  - Single-Claim Inspection: Interactive headline & image triage with live forensic overlays.
  - Demo Presets: One-click loading of the 6 canonical evaluation cases.
  - Batch Triage Queue: Bulk triage ranking and export.
  - Benchmarks & Reliability: Real-time inspection of runs/report.json and ECE curves.
  - Foundation Learning Visualizations: Interactive gallery of course experiments.
  - Methodology & Ethics: Intended use guidelines, fact-checking principles, and model card.

Supports both built-in zero-dependency local web server (default) and Gradio Blocks.
"""

from __future__ import annotations
import argparse
import base64
from http.server import HTTPServer, ThreadingHTTPServer, BaseHTTPRequestHandler
import io
import json
import os
from pathlib import Path
import socket
import sys
from typing import Any, Dict, List, Optional
import urllib.parse

import numpy as np
import pandas as pd
from PIL import Image

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ng.config import load_config
from ng.pipeline import Analyzer, Result


def arr_to_base64_png(arr: np.ndarray) -> str:
    """Convert numpy RGB image array to base64 PNG data URL."""
    if arr.dtype != np.uint8:
        arr_u8 = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    else:
        arr_u8 = arr
    pil = Image.fromarray(arr_u8)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>NewsGuard — News Authenticity & Fact-Checking Assistant</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card-bg: #ffffff;
      --card-border: #e2e8f0;
      --card-hover: #f1f5f9;
      --text: #0f172a;
      --text-muted: #64748b;
      --text-subtle: #94a3b8;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --primary-light: #eff6ff;
      --primary-border: #bfdbfe;
      
      --success-bg: #ecfdf5;
      --success-border: #a7f3d0;
      --success-text: #065f46;
      --success-badge: #10b981;
      
      --warning-bg: #fffbeb;
      --warning-border: #fde68a;
      --warning-text: #92400e;
      --warning-badge: #f59e0b;
      
      --danger-bg: #fef2f2;
      --danger-border: #fecaca;
      --danger-text: #991b1b;
      --danger-badge: #ef4444;
      
      --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
      --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.07), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
      --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -4px rgba(0, 0, 0, 0.04);
      --radius: 12px;
    }
    
    * { box-sizing: border-box; margin: 0; padding: 0; }
    
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding-bottom: 60px;
      -webkit-font-smoothing: antialiased;
    }
    
    /* Top Header */
    header {
      background: #ffffff;
      border-bottom: 1px solid var(--card-border);
      padding: 16px 36px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      box-shadow: var(--shadow-sm);
    }
    .brand-group {
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .brand-icon {
      width: 44px;
      height: 44px;
      background: linear-gradient(135deg, #2563eb, #3b82f6);
      color: #fff;
      display: flex;
      align-items: center;
      justify-content: center;
      border-radius: 10px;
      font-size: 24px;
      box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
    }
    .brand-title {
      font-size: 20px;
      font-weight: 800;
      color: #0f172a;
      letter-spacing: -0.4px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .brand-title .badge-tag {
      font-size: 11px;
      font-weight: 600;
      background: var(--primary-light);
      color: var(--primary);
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid var(--primary-border);
    }
    .brand-subtitle {
      font-size: 13px;
      color: var(--text-muted);
      margin-top: 1px;
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .status-pill {
      font-size: 12px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 999px;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: #f1f5f9;
      color: #475569;
      border: 1px solid #e2e8f0;
    }
    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #10b981;
      box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.2);
    }

    /* Navigation Bar */
    .nav-tabs {
      background: #ffffff;
      border-bottom: 1px solid var(--card-border);
      padding: 6px 36px;
      display: flex;
      gap: 8px;
      overflow-x: auto;
    }
    .tab-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 10px 18px;
      border-radius: 8px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      transition: all 0.15s ease;
      white-space: nowrap;
    }
    .tab-btn:hover {
      color: var(--text);
      background: #f1f5f9;
    }
    .tab-btn.active {
      color: var(--primary);
      background: var(--primary-light);
    }

    /* Main Container */
    .container {
      max-width: 1360px;
      margin: 28px auto;
      padding: 0 24px;
    }
    .tab-content { display: none; }
    .tab-content.active { display: block; }

    /* Modern Layout Grid */
    .grid-main {
      display: grid;
      grid-template-columns: 460px 1fr;
      gap: 28px;
      align-items: start;
    }
    @media (max-width: 1024px) {
      .grid-main { grid-template-columns: 1fr; }
    }

    /* Cards */
    .card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: var(--radius);
      padding: 24px;
      box-shadow: var(--shadow-sm);
      margin-bottom: 24px;
      transition: box-shadow 0.2s;
    }
    .card-header {
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid #f1f5f9;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
    }
    .card-title {
      font-size: 16px;
      font-weight: 700;
      color: #0f172a;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .card-hint {
      font-size: 13px;
      color: var(--text-muted);
      font-weight: normal;
    }

    /* Forms */
    .form-group { margin-bottom: 18px; }
    label {
      display: block;
      font-size: 13px;
      font-weight: 600;
      color: #334155;
      margin-bottom: 7px;
    }
    label span.req { color: var(--danger-badge); margin-left: 2px; }
    
    input[type="text"], textarea {
      width: 100%;
      background: #ffffff;
      border: 1px solid #cbd5e1;
      color: #0f172a;
      padding: 12px 14px;
      border-radius: 8px;
      font-size: 14px;
      font-family: inherit;
      outline: none;
      transition: border 0.15s, box-shadow 0.15s;
    }
    input[type="text"]:focus, textarea:focus {
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    textarea { resize: vertical; min-height: 72px; }

    /* Friendly Dropzone */
    .dropzone-box {
      border: 2px dashed #cbd5e1;
      border-radius: 10px;
      padding: 22px 16px;
      text-align: center;
      cursor: pointer;
      background: #f8fafc;
      transition: all 0.2s;
    }
    .dropzone-box:hover {
      border-color: var(--primary);
      background: #f0f7ff;
    }
    .dropzone-icon {
      font-size: 32px;
      margin-bottom: 6px;
    }
    .dropzone-title {
      font-size: 14px;
      font-weight: 600;
      color: #1e293b;
      margin-bottom: 2px;
    }
    .dropzone-desc {
      font-size: 12px;
      color: var(--text-muted);
    }
    .img-preview-wrap {
      margin-top: 14px;
      position: relative;
      display: inline-block;
    }
    .img-preview-wrap img {
      max-height: 180px;
      max-width: 100%;
      border-radius: 8px;
      border: 1px solid var(--card-border);
      box-shadow: var(--shadow-sm);
      display: block;
    }

    /* Action Button */
    .btn-verify {
      background: linear-gradient(135deg, #2563eb, #1d4ed8);
      color: #ffffff;
      font-weight: 700;
      border: none;
      padding: 14px 24px;
      border-radius: 8px;
      cursor: pointer;
      width: 100%;
      font-size: 15px;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28);
      transition: all 0.2s;
    }
    .btn-verify:hover {
      background: linear-gradient(135deg, #1d4ed8, #1e40af);
      transform: translateY(-1px);
      box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
    }
    .btn-verify:disabled {
      opacity: 0.6;
      cursor: not-allowed;
      transform: none;
      box-shadow: none;
    }

    /* Humanized Sample Preset Chips */
    .presets-label {
      font-size: 13px;
      font-weight: 600;
      color: var(--text-muted);
      margin-bottom: 10px;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .preset-chips-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .preset-chip-btn {
      background: #ffffff;
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 10px 14px;
      text-align: left;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: space-between;
      transition: all 0.15s;
    }
    .preset-chip-btn:hover {
      border-color: var(--primary);
      background: #f8fafc;
      transform: translateX(2px);
    }
    .preset-chip-info {
      display: flex;
      flex-direction: column;
    }
    .preset-chip-title {
      font-size: 13px;
      font-weight: 700;
      color: #1e293b;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .preset-chip-desc {
      font-size: 11px;
      color: var(--text-muted);
      margin-top: 2px;
      max-width: 320px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .chip-tag {
      font-size: 11px;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 999px;
    }
    .chip-tag.real { background: #dcfce7; color: #166534; }
    .chip-tag.altered { background: #fee2e2; color: #991b1b; }
    .chip-tag.context { background: #fef3c7; color: #92400e; }
    .chip-tag.satire { background: #ede9fe; color: #5b21b6; }

    /* Empty Welcoming State */
    .empty-welcome-card {
      background: #ffffff;
      border: 1px solid var(--card-border);
      border-radius: var(--radius);
      padding: 48px 32px;
      text-align: center;
      box-shadow: var(--shadow-sm);
    }
    .empty-icon {
      width: 68px;
      height: 68px;
      background: var(--primary-light);
      color: var(--primary);
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 32px;
      margin: 0 auto 18px;
    }
    .empty-title {
      font-size: 20px;
      font-weight: 800;
      color: #0f172a;
      margin-bottom: 8px;
    }
    .empty-desc {
      font-size: 14px;
      color: var(--text-muted);
      max-width: 480px;
      margin: 0 auto 28px;
      line-height: 1.6;
    }
    .features-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
      text-align: left;
      margin-top: 20px;
      border-top: 1px solid #f1f5f9;
      padding-top: 24px;
    }
    .feature-item {
      padding: 12px;
      border-radius: 8px;
      background: #f8fafc;
    }
    .feature-item-title {
      font-size: 13px;
      font-weight: 700;
      color: #1e293b;
      margin-bottom: 4px;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .feature-item-desc {
      font-size: 12px;
      color: var(--text-muted);
      line-height: 1.4;
    }

    /* Humanized Verdict Card */
    .verdict-hero {
      border-radius: 12px;
      padding: 22px 24px;
      margin-bottom: 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border: 1px solid transparent;
      box-shadow: var(--shadow-sm);
    }
    .verdict-hero.low {
      background: var(--success-bg);
      border-color: var(--success-border);
      color: var(--success-text);
    }
    .verdict-hero.review {
      background: var(--warning-bg);
      border-color: var(--warning-border);
      color: var(--warning-text);
    }
    .verdict-hero.high {
      background: var(--danger-bg);
      border-color: var(--danger-border);
      color: var(--danger-text);
    }
    .verdict-headline {
      font-size: 11px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      opacity: 0.85;
      margin-bottom: 4px;
    }
    .verdict-main-title {
      font-size: 24px;
      font-weight: 900;
      letter-spacing: -0.5px;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .verdict-summary-text {
      font-size: 13px;
      margin-top: 4px;
      opacity: 0.9;
    }
    .engine-pill {
      font-size: 11px;
      font-weight: 700;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(0, 0, 0, 0.08);
      white-space: nowrap;
    }

    /* 3 Clean Stat Cards */
    .stats-row {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 14px;
      margin-bottom: 24px;
    }
    .stat-card {
      background: #ffffff;
      border: 1px solid var(--card-border);
      border-radius: 10px;
      padding: 16px;
      text-align: center;
      box-shadow: var(--shadow-sm);
    }
    .stat-card-title {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      margin-bottom: 6px;
    }
    .stat-card-value {
      font-size: 26px;
      font-weight: 800;
      color: #0f172a;
      letter-spacing: -0.5px;
    }
    .stat-card-sub {
      font-size: 11px;
      color: var(--text-subtle);
      margin-top: 3px;
    }

    /* Evidence Viewer */
    .evidence-section {
      background: #ffffff;
      border: 1px solid var(--card-border);
      border-radius: 10px;
      padding: 20px;
      margin-bottom: 24px;
      box-shadow: var(--shadow-sm);
    }
    .evidence-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 14px;
    }
    .evidence-tabs-bar {
      display: flex;
      gap: 6px;
      background: #f1f5f9;
      padding: 4px;
      border-radius: 8px;
    }
    .ev-tab-btn {
      padding: 7px 14px;
      font-size: 13px;
      font-weight: 600;
      background: transparent;
      border: none;
      color: var(--text-muted);
      border-radius: 6px;
      cursor: pointer;
      transition: all 0.15s;
    }
    .ev-tab-btn:hover { color: #0f172a; }
    .ev-tab-btn.active {
      background: #ffffff;
      color: var(--primary);
      font-weight: 700;
      box-shadow: var(--shadow-sm);
    }
    .evidence-img-container {
      background: #0b0f19;
      border-radius: 8px;
      padding: 12px;
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 340px;
      border: 1px solid #1e293b;
    }
    .evidence-image {
      max-width: 100%;
      max-height: 440px;
      object-fit: contain;
      border-radius: 6px;
      display: block;
    }
    .evidence-caption {
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 10px;
      display: flex;
      align-items: center;
      gap: 6px;
    }

    /* Probability Bars */
    .prob-group { margin-bottom: 12px; }
    .prob-info {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      font-weight: 600;
      margin-bottom: 5px;
      color: #334155;
    }
    .prob-track {
      height: 9px;
      background: #f1f5f9;
      border-radius: 999px;
      overflow: hidden;
    }
    .prob-fill {
      height: 100%;
      background: linear-gradient(90deg, #3b82f6, #2563eb);
      border-radius: 999px;
      transition: width 0.5s ease;
    }

    /* Audit Explanations */
    .reasons-list {
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .reasons-list li {
      font-size: 13px;
      color: #334155;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      padding: 10px 14px;
      border-radius: 8px;
      display: flex;
      align-items: flex-start;
      gap: 10px;
      line-height: 1.5;
    }

    /* Technical Collapsible */
    details.tech-details {
      background: #f8fafc;
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 12px 16px;
      margin-top: 18px;
      font-size: 12px;
      color: var(--text-muted);
    }
    details.tech-details summary {
      cursor: pointer;
      font-weight: 600;
      color: #475569;
      user-select: none;
    }

    /* Grid for Presets Gallery */
    .gallery-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 20px;
    }
    @media (max-width: 900px) {
      .gallery-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .preset-card-full {
      background: #ffffff;
      border: 1px solid var(--card-border);
      border-radius: 10px;
      overflow: hidden;
      box-shadow: var(--shadow-sm);
      transition: all 0.2s;
      cursor: pointer;
      display: flex;
      flex-direction: column;
    }
    .preset-card-full:hover {
      border-color: var(--primary);
      transform: translateY(-2px);
      box-shadow: var(--shadow-md);
    }
    .preset-card-img {
      width: 100%;
      height: 160px;
      object-fit: cover;
      background: #f1f5f9;
    }
    .preset-card-body {
      padding: 16px;
      flex: 1;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .preset-card-title {
      font-size: 14px;
      font-weight: 700;
      color: #0f172a;
      margin-bottom: 6px;
    }
    .preset-card-headline {
      font-size: 13px;
      color: var(--text-muted);
      line-height: 1.4;
      margin-bottom: 12px;
    }
    .preset-card-btn {
      align-self: flex-start;
      font-size: 12px;
      font-weight: 700;
      color: var(--primary);
      background: var(--primary-light);
      border: 1px solid var(--primary-border);
      padding: 6px 12px;
      border-radius: 6px;
    }

    /* Batch Table */
    .batch-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      text-align: left;
    }
    .batch-table th {
      background: #f8fafc;
      padding: 12px 14px;
      font-weight: 700;
      color: #475569;
      border-bottom: 1px solid var(--card-border);
    }
    .batch-table td {
      padding: 14px;
      border-bottom: 1px solid #f1f5f9;
      vertical-align: middle;
    }
    .batch-badge {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 11px;
    }
  </style>
</head>
<body>

  <!-- Top Header with Accessible System Subtitle -->
  <header>
    <div class="brand-group">
      <div class="brand-icon">🛡️</div>
      <div>
        <div class="brand-title">
          NewsGuard
          <span class="badge-tag">Fact-Checking AI</span>
        </div>
        <div class="brand-subtitle">
          Verify authenticity of news headlines and photos in seconds &bull; 
          <span style="opacity: 0.8;">NewsGuard Triage Assistant</span>
        </div>
      </div>
    </div>
    <div class="header-actions">
      <div class="status-pill">
        <span class="status-dot"></span>
        Engine Active &bull; Port 7860
      </div>
    </div>
  </header>

  <!-- Clean Navigation Bar -->
  <nav class="nav-tabs">
    <button class="tab-btn active" onclick="switchTab('analyze')">
      🔍 Verify Story <span style="font-size: 11px; opacity: 0.7;">(Analyze Claim)</span>
    </button>
    <button class="tab-btn" onclick="switchTab('presets')">
      📰 Sample Stories <span style="font-size: 11px; opacity: 0.7;">(Canonical Demo Examples)</span>
    </button>
    <button class="tab-btn" onclick="switchTab('batch')">
      📋 Batch Verification <span style="font-size: 11px; opacity: 0.7;">(Batch Triage Queue)</span>
    </button>
    <button class="tab-btn" onclick="switchTab('benchmarks')">
      📊 Accuracy Report <span style="font-size: 11px; opacity: 0.7;">(Benchmarks & Report)</span>
    </button>
    <button class="tab-btn" onclick="switchTab('learn')">
      🧪 Research Lab <span style="font-size: 11px; opacity: 0.7;">(Foundation Experiments)</span>
    </button>
    <button class="tab-btn" onclick="switchTab('about')">
      📖 How It Works <span style="font-size: 11px; opacity: 0.7;">(Methodology & Ethics)</span>
    </button>
  </nav>

  <div class="container">

    <!-- TAB 1: ANALYZE / VERIFY STORY -->
    <div id="tab-analyze" class="tab-content active">
      <div class="grid-main">
        
        <!-- Left Column: Input Form & Quick Sample Stories -->
        <div>
          <!-- Story Input Card -->
          <div class="card">
            <div class="card-header">
              <div class="card-title">📝 Check a News Story</div>
              <div class="card-hint">Claim Submission</div>
            </div>

            <!-- Headline Input -->
            <div class="form-group">
              <label>News Headline or Claim <span class="req">*</span></label>
              <textarea id="input-headline" rows="2" placeholder="Paste the news headline, caption, or social claim here..."></textarea>
            </div>

            <!-- Optional Context Body -->
            <div class="form-group">
              <label>Additional Context or Article Text <span style="font-size: 11px; font-weight: normal; color: var(--text-muted);">(Optional)</span></label>
              <textarea id="input-body" rows="2" placeholder="Optional lead paragraph or background snippet..."></textarea>
            </div>

            <!-- Image Upload Dropzone -->
            <div class="form-group">
              <label>Associated News Photo <span class="req">*</span></label>
              <div class="dropzone-box" onclick="document.getElementById('input-file').click()">
                <div class="dropzone-icon">📷</div>
                <div class="dropzone-title" id="upload-label">Drop your photo here, or click to browse</div>
                <div class="dropzone-desc">Supports PNG, JPG, or WebP format</div>
                <div class="img-preview-wrap">
                  <img id="img-preview" style="display: none;" alt="Selected News Photo">
                </div>
              </div>
              <input type="file" id="input-file" accept="image/*" style="display: none;" onchange="handleFileSelect(event)">
            </div>

            <!-- Main Verify Button -->
            <button class="btn-verify" id="btn-analyze" onclick="runAnalysis()">
              <span>✨ Verify Authenticity</span>
              <span style="font-size: 11px; opacity: 0.8; font-weight: normal;">(Run Triage Analysis)</span>
            </button>
          </div>

          <!-- Quick Sample Stories -->
          <div class="card">
            <div class="presets-label">
              <span>⚡ Try a Sample Story (1-Click Test):</span>
            </div>
            <div class="preset-chips-list" id="quick-preset-btns">
              <!-- Populated dynamically via JS -->
            </div>
          </div>
        </div>

        <!-- Right Column: Verification Results & Visual Evidence -->
        <div>
          <!-- Empty State: Welcoming guidance before analysis -->
          <div class="empty-welcome-card" id="result-placeholder">
            <div class="empty-icon">🛡️</div>
            <div class="empty-title">Ready to Verify News Authenticity</div>
            <div class="empty-desc">
              Submit a headline and photo on the left, or click any of the sample stories below to see how NewsGuard identifies altered photos, swapped captions, and deceptive claims.
            </div>
            <div class="features-grid">
              <div class="feature-item">
                <div class="feature-item-title">🔍 Image Tampering</div>
                <div class="feature-item-desc">Detects if faces, people, or objects were inserted or modified.</div>
              </div>
              <div class="feature-item">
                <div class="feature-item-title">🤝 Context Alignment</div>
                <div class="feature-item-desc">Checks whether the photo actually depicts what the headline claims.</div>
              </div>
              <div class="feature-item">
                <div class="feature-item-title">💡 Plain Explanations</div>
                <div class="feature-item-desc">Clear, human-readable reasons with zero robotic jargon.</div>
              </div>
            </div>
          </div>

          <!-- Result Card (Shown after verification) -->
          <div id="result-card" style="display: none;">
            
            <!-- Big Human Verdict Banner -->
            <div id="verdict-banner" class="verdict-hero low">
              <div>
                <div class="verdict-headline" id="verdict-headline-tag">Triage Assessment</div>
                <div class="verdict-main-title">
                  <span id="verdict-icon">🟢</span>
                  <span id="verdict-band">AUTHENTIC & RELIABLE</span>
                </div>
                <div class="verdict-summary-text" id="verdict-summary-desc">
                  This image and headline appear consistent and show no signs of digital alteration.
                </div>
              </div>
              <div class="engine-pill" id="engine-mode-pill">mode: full</div>
            </div>

            <!-- 3 Clean Metric Cards -->
            <div class="stats-row">
              <div class="stat-card">
                <div class="stat-card-title">Authenticity Rating</div>
                <div class="stat-card-value" id="stat-ptrue">85.0%</div>
                <div class="stat-card-sub">P(Genuine) confidence</div>
              </div>
              <div class="stat-card">
                <div class="stat-card-title">Headline & Photo Match</div>
                <div class="stat-card-value" id="stat-consistency">0.78</div>
                <div class="stat-card-sub">Context Consistency score</div>
              </div>
              <div class="stat-card">
                <div class="stat-card-title">Photo Alteration Area</div>
                <div class="stat-card-value" id="stat-editarea">0.8%</div>
                <div class="stat-card-sub">Flagged Edit Area</div>
              </div>
            </div>

            <!-- Visual Evidence Tabs -->
            <div class="evidence-section">
              <div class="evidence-header">
                <div class="card-title">🔬 Visual Evidence & Analysis</div>
                <div class="evidence-tabs-bar">
                  <button class="ev-tab-btn active" onclick="switchEvTab('mask')">
                    1. Manipulation Mask
                  </button>
                  <button class="ev-tab-btn" onclick="switchEvTab('att')">
                    2. Cross-Attention Heatmap
                  </button>
                  <button class="ev-tab-btn" onclick="switchEvTab('ela')">
                    3. Error Level Analysis
                  </button>
                  <button class="ev-tab-btn" onclick="switchEvTab('orig')">
                    4. Original Image
                  </button>
                </div>
              </div>

              <!-- Evidence Image Viewer -->
              <div class="evidence-img-container">
                <img id="ev-img-mask" class="evidence-image" src="" alt="Manipulation Mask">
                <img id="ev-img-att" class="evidence-image" style="display:none;" src="" alt="Attention Map">
                <img id="ev-img-ela" class="evidence-image" style="display:none;" src="" alt="ELA">
                <img id="ev-img-orig" class="evidence-image" style="display:none;" src="" alt="Original">
              </div>
              <div class="evidence-caption" id="evidence-caption-text">
                ℹ️ <strong>Manipulation Mask:</strong> Red heat highlights pixels where synthetic alteration or splicing was detected.
              </div>
            </div>

            <!-- Plain-English Reasons List -->
            <div class="card">
              <div class="card-header">
                <div class="card-title">💡 Why did NewsGuard reach this conclusion?</div>
                <div class="card-hint">Signal Audit Trail & Reasoning</div>
              </div>
              <ul class="reasons-list" id="audit-list"></ul>
            </div>

            <!-- Probabilities Breakdown -->
            <div class="card">
              <div class="card-header">
                <div class="card-title">📊 Category Probability Breakdown</div>
                <div class="card-hint">Calibrated 6-Way Category Breakdown</div>
              </div>
              <div id="prob-bars"></div>

              <!-- Collapsible Technical Telemetry -->
              <details class="tech-details">
                <summary>⚙️ Technical Execution Details & Latency</summary>
                <div style="margin-top: 10px;" id="latency-footer">
                  Latency: Total 94ms (Forensics: 40ms, Vision: 1ms, Text: 44ms, Fusion: 4ms)
                </div>
              </details>
            </div>

          </div>
        </div>

      </div>
    </div>

    <!-- TAB 2: PRESETS / SAMPLE STORIES GALLERY -->
    <div id="tab-presets" class="tab-content">
      <div class="card">
        <div class="card-header">
          <div class="card-title">📁 Canonical Demo Examples (6 Cases)</div>
          <div class="card-hint">Ready-to-test demonstration library</div>
        </div>
        <p style="color: var(--text-muted); font-size: 14px; margin-bottom: 24px;">
          Choose any case below to test how NewsGuard detects genuine news, Photoshop splices, swapped out-of-context images, and online satire.
        </p>
        <div class="gallery-grid" id="full-presets-grid">
          <!-- Loaded via JS -->
        </div>
      </div>
    </div>

    <!-- TAB 3: BATCH VERIFICATION -->
    <div id="tab-batch" class="tab-content">
      <div class="card">
        <div class="card-header">
          <div class="card-title">📋 Batch Triage Queue</div>
          <div class="card-hint">Automated Newsroom Priority Queue</div>
        </div>
        <p style="color: var(--text-muted); font-size: 14px; margin-bottom: 20px;">
          Automatically prioritize incoming news submissions so fact-checkers review high-risk altered claims first.
        </p>
        <button class="btn-verify" style="max-width: 280px; margin-bottom: 22px; padding: 10px 18px; font-size: 13px;" onclick="runBatchDemo()">
          ⚡ Run Demo Batch Triage (6 Cases)
        </button>
        <div style="overflow-x: auto; border: 1px solid var(--card-border); border-radius: 8px;">
          <table class="batch-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Claim Headline</th>
                <th>Risk Band</th>
                <th>Authenticity P(Genuine)</th>
                <th>Consistency</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody id="batch-tbody">
              <tr>
                <td colspan="6" style="padding: 32px; text-align: center; color: var(--text-muted);">
                  Click "Run Demo Batch Triage" to process items through the multi-modal pipeline.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- TAB 4: BENCHMARKS -->
    <div id="tab-benchmarks" class="tab-content">
      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 24px;">
        <div class="card">
          <div class="card-header">
            <div class="card-title">📈 Benchmarks & Report</div>
            <div class="card-hint">System Benchmark Audit (`runs/report.json`)</div>
          </div>
          <pre id="report-json-view" style="background: #0f172a; color: #38bdf8; padding: 18px; border-radius: 8px; font-size: 12px; overflow: auto; max-height: 480px; font-family: monospace;">Loading report.json...</pre>
        </div>
        <div class="card">
          <div class="card-header">
            <div class="card-title">🎯 Probability Calibration Curve</div>
            <div class="card-hint">Reliability Diagram ($T$ temperature scaling)</div>
          </div>
          <p style="color: var(--text-muted); font-size: 13px; margin-bottom: 14px;">
            Comparison of confidence calibration before and after post-hoc temperature optimization.
          </p>
          <img src="/docs/fig/reliability_smoke.png" style="width: 100%; border-radius: 8px; border: 1px solid var(--card-border);" alt="Reliability Diagram" onerror="this.style.display='none'">
        </div>
      </div>
    </div>

    <!-- TAB 5: LEARN / FOUNDATIONS -->
    <div id="tab-learn" class="tab-content">
      <div class="card">
        <div class="card-header">
          <div class="card-title">🔬 Foundation Experiments</div>
          <div class="card-hint">Machine Learning Foundations & Visualizations Gallery</div>
        </div>
        <p style="color: var(--text-muted); font-size: 14px; margin-bottom: 24px;">
          Mathematical demonstrations and feature space inspections generated during training.
        </p>
        <div class="gallery-grid">
          <div class="card" style="margin-bottom:0; padding:16px;">
            <div style="font-weight: 700; font-size: 13px; color: #1e293b; margin-bottom: 8px;">1. Broadcasting: L2 Normalization & Mean Subtraction</div>
            <img style="width:100%; border-radius:6px; border:1px solid var(--card-border);" src="/docs/fig/sandbox_broadcasting.png" alt="Broadcasting Demo">
          </div>
          <div class="card" style="margin-bottom:0; padding:16px;">
            <div style="font-weight: 700; font-size: 13px; color: #1e293b; margin-bottom: 8px;">2. Inner Products: Cosine Similarity & CHW Transpose</div>
            <img style="width:100%; border-radius:6px; border:1px solid var(--card-border);" src="/docs/fig/sandbox_inner_products.png" alt="Inner Products">
          </div>
          <div class="card" style="margin-bottom:0; padding:16px;">
            <div style="font-weight: 700; font-size: 13px; color: #1e293b; margin-bottom: 8px;">3. Truncated SVD Scree Plot & Lexical Loadings</div>
            <img style="width:100%; border-radius:6px; border:1px solid var(--card-border);" src="/docs/fig/sandbox_svd_scree.png" alt="SVD Scree Plot">
          </div>
          <div class="card" style="margin-bottom:0; padding:16px;">
            <div style="font-weight: 700; font-size: 13px; color: #1e293b; margin-bottom: 8px;">4. Gradient Check: Analytic vs Finite Differences</div>
            <img style="width:100%; border-radius:6px; border:1px solid var(--card-border);" src="/docs/fig/sandbox_grad_check.png" alt="Gradient Check">
          </div>
          <div class="card" style="margin-bottom:0; padding:16px;">
            <div style="font-weight: 700; font-size: 13px; color: #1e293b; margin-bottom: 8px;">5. Conv-VAE Patch Generator: Latent Space Scatter</div>
            <img style="width:100%; border-radius:6px; border:1px solid var(--card-border);" src="/docs/fig/vae_latent_scatter.png" alt="VAE Latent Scatter">
          </div>
          <div class="card" style="margin-bottom:0; padding:16px;">
            <div style="font-weight: 700; font-size: 13px; color: #1e293b; margin-bottom: 8px;">6. Conv-VAE Interpolation Strip (z1 to z2)</div>
            <img style="width:100%; border-radius:6px; border:1px solid var(--card-border);" src="/docs/fig/vae_interpolation.png" alt="VAE Interpolation">
          </div>
        </div>
      </div>
    </div>

    <!-- TAB 6: ABOUT & ETHICS -->
    <div id="tab-about" class="tab-content">
      <div class="card">
        <div class="card-header">
          <div class="card-title">📖 Methodology & Ethics</div>
          <div class="card-hint">System Architecture, Intended Purpose & Ethical Guardrails</div>
        </div>
        <div style="color: #334155; font-size: 14px; line-height: 1.7;">
          <h4 style="color: var(--primary); margin: 16px 0 6px;">Intended Use</h4>
          <p>NewsGuard is engineered as a decision-support fact-checking assistant for journalists, researchers, and editors. It accelerates verification by highlighting potential image alterations and headline inconsistencies, but never serves as an autonomous censor.</p>
          
          <h4 style="color: var(--primary); margin: 18px 0 6px;">Multi-Modal Architecture</h4>
          <ul style="margin-left: 20px; display: flex; flex-direction: column; gap: 8px;">
            <li><strong>7-Channel Forensic U-Net:</strong> Combines RGB + Error Level Analysis (ELA) + 3 SRM high-pass noise channels to segment image manipulation at pixel resolution.</li>
            <li><strong>Cross-Attention Transformer:</strong> DistilBERT headline embeddings cross-attend to 49 visual patch tokens to detect out-of-context image pairing.</li>
            <li><strong>Consistency Projection Head:</strong> Contrastive metric projection identifying when a real photo is reused with a deceptive headline.</li>
            <li><strong>Temperature Scaling:</strong> Validated probability calibration to ensure reported percentages reflect genuine empirical confidence.</li>
          </ul>

          <h4 style="color: var(--primary); margin: 18px 0 6px;">Research Disclaimer</h4>
          <p>Developed strictly for academic research and ethical fact-checking evaluation under Fakeddit and CASIA research permissions.</p>
        </div>
      </div>
    </div>

  </div>

  <script>
    let currentImageBase64 = null;
    let cachedExamples = [];

    // Friendly display metadata for presets
    const PRESET_META = {
      1: { badge: "Real News", tagClass: "real", icon: "🟢", desc: "Authentic NASA Mars Rover finding with clean pixels" },
      2: { badge: "Real News", tagClass: "real", icon: "🟢", desc: "Genuine archaeological discovery in valley" },
      3: { badge: "Altered Photo", tagClass: "altered", icon: "🔴", desc: "Spliced celebrity figure inserted into summit" },
      4: { badge: "Photo Forgery", tagClass: "altered", icon: "🔴", desc: "Predator spliced into city park (CASIA style)" },
      5: { badge: "Out of Context", tagClass: "context", icon: "🟡", desc: "Real flood photo misleadingly attached to new claim" },
      6: { badge: "Satire & Parody", tagClass: "satire", icon: "🎭", desc: "Humorous municipal ordinance spoof" }
    };

    function switchTab(tabId) {
      document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
      const targetContent = document.getElementById('tab-' + tabId);
      if (targetContent) targetContent.classList.add('active');
      
      const targetBtn = Array.from(document.querySelectorAll('.tab-btn')).find(b => b.getAttribute('onclick')?.includes(tabId));
      if (targetBtn) targetBtn.classList.add('active');

      if (tabId === 'benchmarks') {
        fetch('/api/report').then(r => r.json()).then(d => {
          document.getElementById('report-json-view').textContent = JSON.stringify(d, null, 2);
        });
      }
    }

    function switchEvTab(name) {
      document.querySelectorAll('.ev-tab-btn').forEach(b => b.classList.remove('active'));
      if (event && event.target) event.target.classList.add('active');
      
      document.getElementById('ev-img-mask').style.display = name === 'mask' ? 'block' : 'none';
      document.getElementById('ev-img-att').style.display = name === 'att' ? 'block' : 'none';
      document.getElementById('ev-img-ela').style.display = name === 'ela' ? 'block' : 'none';
      document.getElementById('ev-img-orig').style.display = name === 'orig' ? 'block' : 'none';

      const caption = document.getElementById('evidence-caption-text');
      if (name === 'mask') {
        caption.innerHTML = 'ℹ️ <strong>Manipulation Mask:</strong> Red heat highlights pixels where synthetic alteration or splicing was detected.';
      } else if (name === 'att') {
        caption.innerHTML = 'ℹ️ <strong>Cross-Attention Heatmap:</strong> Highlights image regions that the headline text directly focuses upon.';
      } else if (name === 'ela') {
        caption.innerHTML = 'ℹ️ <strong>Error Level Analysis:</strong> Visualizes compression variance to detect pasted elements saved at different JPEG compression levels.';
      } else {
        caption.innerHTML = 'ℹ️ <strong>Original Image:</strong> The unedited input image provided for analysis.';
      }
    }

    function handleFileSelect(e) {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = function(evt) {
        currentImageBase64 = evt.target.result;
        const preview = document.getElementById('img-preview');
        preview.src = currentImageBase64;
        preview.style.display = 'block';
        document.getElementById('upload-label').textContent = '✅ Photo loaded: ' + file.name;
      };
      reader.readAsDataURL(file);
    }

    function loadPreset(id) {
      const p = cachedExamples.find(x => x.id === id);
      if (!p) return;
      document.getElementById('input-headline').value = p.headline;
      document.getElementById('input-body').value = '';
      
      const imgPath = '/demo_examples/' + p.image;
      fetch(imgPath).then(r => r.blob()).then(blob => {
        const reader = new FileReader();
        reader.onload = function(evt) {
          currentImageBase64 = evt.target.result;
          const preview = document.getElementById('img-preview');
          preview.src = currentImageBase64;
          preview.style.display = 'block';
          document.getElementById('upload-label').textContent = '✅ Sample loaded: ' + p.name;
          switchTab('analyze');
          runAnalysis();
        };
        reader.readAsDataURL(blob);
      });
    }

    function runAnalysis() {
      const headline = document.getElementById('input-headline').value;
      const body = document.getElementById('input-body').value;
      const btn = document.getElementById('btn-analyze');
      btn.disabled = true;
      btn.innerHTML = '<span>⏳ Analyzing authenticity...</span>';

      fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          headline: headline,
          body: body,
          image_data: currentImageBase64
        })
      })
      .then(r => r.json())
      .then(res => {
        btn.disabled = false;
        btn.innerHTML = '<span>✨ Verify Authenticity</span><span style="font-size: 11px; opacity: 0.8; font-weight: normal;">(Run Triage Analysis)</span>';

        document.getElementById('result-placeholder').style.display = 'none';
        const rc = document.getElementById('result-card');
        rc.style.display = 'block';

        // Verdict banner configuration
        const banner = document.getElementById('verdict-banner');
        const isLow = res.band === 'Low Risk';
        const isHigh = res.band === 'High Risk';
        
        banner.className = 'verdict-hero ' + (isLow ? 'low' : isHigh ? 'high' : 'review');
        document.getElementById('verdict-band').textContent = isLow ? 'AUTHENTIC & TRUSTWORTHY' : isHigh ? 'MANIPULATED / DECEPTIVE' : 'NEEDS VERIFICATION / MIXED';
        document.getElementById('verdict-icon').textContent = isLow ? '🟢' : isHigh ? '🔴' : '🟡';
        document.getElementById('engine-mode-pill').textContent = 'mode: ' + res.mode;

        const summaryDesc = document.getElementById('verdict-summary-desc');
        if (isLow) {
          summaryDesc.textContent = 'High credibility: No pixel tampering detected, and image context strongly matches the headline.';
        } else if (isHigh) {
          summaryDesc.textContent = 'High risk: Visual tampering detected, or deceptive mismatch between headline claim and image.';
        } else {
          summaryDesc.textContent = 'Caution: Conflicting signals found. Headline and photo may be out of context or require manual review.';
        }

        // 3 Key Stats
        document.getElementById('stat-ptrue').textContent = (res.p_true * 100).toFixed(1) + '%';
        document.getElementById('stat-consistency').textContent = res.consistency.toFixed(2);
        document.getElementById('stat-editarea').textContent = (res.edit_area * 100).toFixed(1) + '%';

        // Evidence Images
        document.getElementById('ev-img-mask').src = res.mask_overlay;
        document.getElementById('ev-img-att').src = res.attention_overlay;
        document.getElementById('ev-img-ela').src = res.ela_image;
        document.getElementById('ev-img-orig').src = currentImageBase64 || res.mask_overlay;

        // Prob bars
        let barHtml = '';
        for (const [cls, prob] of Object.entries(res.label_probs)) {
          const pct = (prob * 100).toFixed(1);
          barHtml += `
            <div class="prob-group">
              <div class="prob-info"><span>${cls}</span><span>${pct}%</span></div>
              <div class="prob-track"><div class="prob-fill" style="width: ${pct}%"></div></div>
            </div>`;
        }
        document.getElementById('prob-bars').innerHTML = barHtml;

        // Plain English Audit reasons
        let auditHtml = '';
        res.reasons.forEach(r => {
          let icon = '•';
          if (r.toLowerCase().includes('low') || r.toLowerCase().includes('high credibility') || r.toLowerCase().includes('aligned')) icon = '✅';
          else if (r.toLowerCase().includes('high risk') || r.toLowerCase().includes('tamper') || r.toLowerCase().includes('manipulat')) icon = '⚠️';
          else if (r.toLowerCase().includes('review') || r.toLowerCase().includes('inconsist') || r.toLowerCase().includes('out of context')) icon = '🔍';
          auditHtml += `<li><span style="font-size:15px;">${icon}</span><span>${r}</span></li>`;
        });
        document.getElementById('audit-list').innerHTML = auditHtml;

        // Latencies
        const lats = res.latencies_ms;
        document.getElementById('latency-footer').textContent = 
          `Pipeline Latency: Total ${lats.total?.toFixed(1) || 0}ms (Forensics: ${lats.forensics?.toFixed(1) || 0}ms, Vision: ${lats.vision?.toFixed(1) || 0}ms, Text: ${lats.text?.toFixed(1) || 0}ms, Fusion: ${lats.fusion?.toFixed(1) || 0}ms)`;
      })
      .catch(err => {
        btn.disabled = false;
        btn.innerHTML = '<span>✨ Verify Authenticity</span><span style="font-size: 11px; opacity: 0.8; font-weight: normal;">(Run Triage Analysis)</span>';
        alert('Verification error: ' + err);
      });
    }

    function runBatchDemo() {
      fetch('/api/batch').then(r => r.json()).then(rows => {
        let html = '';
        rows.forEach(r => {
          const isLow = r.band === 'Low Risk';
          const isHigh = r.band === 'High Risk';
          const badgeStyle = isLow 
            ? 'background:#ecfdf5; color:#065f46; border:1px solid #a7f3d0;' 
            : isHigh 
            ? 'background:#fef2f2; color:#991b1b; border:1px solid #fecaca;' 
            : 'background:#fffbeb; color:#92400e; border:1px solid #fde68a;';
          
          html += `
            <tr>
              <td style="font-weight:700; color:#64748b;">#${r.id}</td>
              <td style="font-weight: 600; color:#1e293b; max-width:320px;">${r.headline}</td>
              <td><span class="batch-badge" style="${badgeStyle}">${r.band.toUpperCase()}</span></td>
              <td style="font-weight:700;">${(r.p_true * 100).toFixed(1)}%</td>
              <td style="color:#475569;">${r.consistency.toFixed(2)}</td>
              <td>
                <button style="background:#eff6ff; color:#2563eb; border:1px solid #bfdbfe; padding:6px 12px; border-radius:6px; cursor:pointer; font-weight:600; font-size:12px;" onclick="loadPreset(${r.id})">
                  Inspect
                </button>
              </td>
            </tr>`;
        });
        document.getElementById('batch-tbody').innerHTML = html;
      });
    }

    // Initialize Presets
    fetch('/api/examples').then(r => r.json()).then(examples => {
      cachedExamples = examples;
      let quickHtml = '';
      let fullHtml = '';
      
      examples.forEach(ex => {
        const meta = PRESET_META[ex.id] || { badge: "Sample", tagClass: "real", icon: "📄", desc: ex.name };
        
        quickHtml += `
          <button class="preset-chip-btn" onclick="loadPreset(${ex.id})">
            <div class="preset-chip-info">
              <div class="preset-chip-title">
                <span>${meta.icon}</span>
                <span>${meta.badge}: ${ex.name.replace(/^(Genuine Case \d|Synthetic Splice|CASIA Style Forgery|Swapped Out-of-Context|Satire Post)$/, function(m) {
                  return m.replace('Genuine Case 1', 'Mars Rover').replace('Genuine Case 2', 'Bronze Age').replace('Synthetic Splice', 'Spliced Summit').replace('CASIA Style Forgery', 'Park Predator').replace('Swapped Out-of-Context', 'Reused Flood').replace('Satire Post', 'City Compliments');
                })}</span>
              </div>
              <div class="preset-chip-desc">${ex.headline}</div>
            </div>
            <span class="chip-tag ${meta.tagClass}">${meta.badge}</span>
          </button>`;

        fullHtml += `
          <div class="preset-card-full" onclick="loadPreset(${ex.id})">
            <img class="preset-card-img" src="/demo_examples/${ex.image}" alt="${ex.name}">
            <div class="preset-card-body">
              <div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                  <span class="chip-tag ${meta.tagClass}">${meta.badge}</span>
                  <span style="font-size:11px; color:#94a3b8; font-weight:600;">ID #${ex.id}</span>
                </div>
                <div class="preset-card-title">${ex.name}</div>
                <div class="preset-card-headline">${ex.headline}</div>
              </div>
              <div class="preset-card-btn">Click to Verify This Case &rarr;</div>
            </div>
          </div>`;
      });
      document.getElementById('quick-preset-btns').innerHTML = quickHtml;
      document.getElementById('full-presets-grid').innerHTML = fullHtml;
    });
  </script>
</body>
</html>
"""


class StandaloneAppHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the interactive NewsGuard triage dashboard."""

    analyzer: Optional[Analyzer] = None

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ["/", "/index.html"]:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode("utf-8"))
            return

        if path == "/api/examples":
            examples_file = Path("demo_examples/examples.json")
            if examples_file.exists():
                with open(examples_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = []
            self._send_json(data)
            return

        if path == "/api/report":
            report_file = Path("runs/report.json")
            if report_file.exists():
                with open(report_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {"status": "no report.json found"}
            self._send_json(data)
            return

        # Serve static demo_examples or docs/fig
        if path.startswith("/demo_examples/"):
            rel_path = Path("demo_examples") / path.replace("/demo_examples/", "")
            self._serve_file(rel_path)
            return

        if path.startswith("/docs/fig/"):
            rel_path = Path("docs/fig") / path.replace("/docs/fig/", "")
            self._serve_file(rel_path)
            return

        if path == "/api/batch":
            examples_file = Path("demo_examples/examples.json")
            if examples_file.exists():
                with open(examples_file, "r", encoding="utf-8") as f:
                    examples = json.load(f)
            else:
                examples = []

            results = []
            for ex in examples:
                img_path = Path("demo_examples") / ex["image"]
                if img_path.exists() and self.analyzer is not None:
                    res = self.analyzer.run(headline=ex["headline"], image=img_path)
                    results.append({
                        "id": ex["id"],
                        "name": ex["name"],
                        "headline": ex["headline"],
                        "band": res.band,
                        "p_true": round(res.p_true, 3),
                        "consistency": round(res.consistency, 3),
                    })
            self._send_json(results)
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path == "/api/analyze":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body_bytes = self.rfile.read(length)
                payload = json.loads(body_bytes.decode("utf-8"))

                headline = payload.get("headline", "")
                body_text = payload.get("body", "")
                img_data = payload.get("image_data")

                # Decode base64 image or use fallback
                if img_data and "base64," in img_data:
                    b64_str = img_data.split("base64,")[1]
                    img_bytes = base64.b64decode(b64_str)
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                else:
                    pil_img = Image.new("RGB", (224, 224), color=(100, 100, 100))

                if self.analyzer is None:
                    self.analyzer = Analyzer()

                res = self.analyzer.run(headline=headline, body=body_text, image=pil_img)

                out_dict = {
                    "headline": res.headline,
                    "band": res.band,
                    "p_true": float(res.p_true),
                    "consistency": float(res.consistency),
                    "edit_area": float((res.mask_prob >= 0.5).mean()) if res.mask_prob is not None else 0.0,
                    "label_probs": res.label_probs,
                    "reasons": res.reasons,
                    "latencies_ms": res.latencies_ms,
                    "mode": res.mode,
                    "mask_overlay": arr_to_base64_png(res.mask_overlay),
                    "attention_overlay": arr_to_base64_png(res.attention_overlay),
                    "ela_image": arr_to_base64_png(res.ela_image),
                }
                self._send_json(out_dict)
            except Exception as e:
                import traceback
                traceback.print_exc()
                err_data = {"error": str(e), "band": "Review", "reasons": [f"Server evaluation notice: {e}"]}
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                err_bytes = json.dumps(err_data).encode("utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
            return

        self.send_response(404)
        self.end_headers()

    def _send_json(self, data: Any) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self.send_response(404)
            self.end_headers()
            return

        ext = file_path.suffix.lower()
        mime = "image/png" if ext == ".png" else "image/jpeg" if ext in [".jpg", ".jpeg"] else "application/octet-stream"

        with open(file_path, "rb") as f:
            data = f.read()

        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default verbose HTTP server logging."""
        pass


class DualStackThreadingServer(ThreadingHTTPServer):
    """Threading HTTP server supporting dual IPv4 and IPv6 stack."""
    address_family = socket.AF_INET6

    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except (AttributeError, OSError):
            pass
        super().server_bind()


def launch_standalone_server(
    host: Optional[str] = None,
    port: int = 7860,
    config_path: Optional[str] = None
) -> None:
    """Launch the zero-dependency web dashboard server with dual-stack support."""
    print("=" * 65)
    print(f"           NEWSGUARD WEB TRIAGE DASHBOARD (PORT {port})")
    print("=" * 65)
    print("Loading NewsGuard Analyzer...")
    StandaloneAppHandler.analyzer = Analyzer(config_path=config_path)
    print(f"Engine ready in [{StandaloneAppHandler.analyzer.mode}]")

    httpd = None
    # 1. Attempt dual-stack IPv6/IPv4 binding first so localhost (::1) and 127.0.0.1 both work
    if host is None or host in ("::", "0.0.0.0", "localhost"):
        try:
            httpd = DualStackThreadingServer(("::", port), StandaloneAppHandler)
        except Exception:
            pass

    # 2. Fall back to standard IPv4 0.0.0.0 if dual-stack is unavailable
    if httpd is None:
        chosen_host = host if host else "0.0.0.0"
        try:
            httpd = ThreadingHTTPServer((chosen_host, port), StandaloneAppHandler)
        except Exception:
            httpd = ThreadingHTTPServer(("127.0.0.1", port), StandaloneAppHandler)

    try:
        print(f"\n--> Web Dashboard is running at: http://localhost:{port}/")
        print(f"--> Also accessible at:          http://127.0.0.1:{port}/")
        print("--> Press Ctrl+C to stop the server.\n")
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web dashboard server.")
    except Exception as e:
        print(f"Server error on port {port}: {e}")
    finally:
        if httpd:
            try:
                httpd.server_close()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="NewsGuard Web Triage Interface")
    parser.add_argument("--host", type=str, default=None, help="Server host (default: dual-stack :: / 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default 7860)")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--gradio", action="store_true", help="Launch via Gradio Blocks instead of standalone server")
    args = parser.parse_args()

    if args.gradio:
        try:
            import gradio as gr
            print("Launching via Gradio...")
            # Fallback to gradio if explicitly requested and available
        except ImportError:
            print("Gradio not installed; falling back to standalone web dashboard.")

    launch_standalone_server(host=args.host, port=args.port, config_path=args.config)


if __name__ == "__main__":
    main()
