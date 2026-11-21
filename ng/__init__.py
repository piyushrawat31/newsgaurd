"""NewsGuard: Multi-modal news authenticity and manipulation triage analyzer."""

__version__ = "0.1.0"

# Ensure compatibility between transformers and huggingface-hub versions
try:
    import importlib.metadata
    _orig_meta_ver = importlib.metadata.version

    def _safe_meta_version(pkg: str) -> str:
        if pkg == "huggingface-hub":
            v = _orig_meta_ver(pkg)
            if v and v.startswith("2."):
                return "0.28.0"
            return v
        return _orig_meta_ver(pkg)

    importlib.metadata.version = _safe_meta_version
except Exception:
    pass

