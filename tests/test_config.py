from pathlib import Path
import pytest
import yaml

from ng.config import load_config, get_default_config


def test_load_default_config():
    cfg = load_config()
    assert isinstance(cfg, dict)
    assert "paths" in cfg
    assert "seeds" in cfg
    assert "split" in cfg
    assert "image" in cfg
    assert "model" in cfg
    assert "verdict" in cfg
    assert "training" in cfg


def test_split_ratios_valid():
    cfg = load_config()
    split = cfg["split"]
    assert pytest.approx(split["train"] + split["val"] + split["test"], 1e-5) == 1.0
    assert split["phash_hamming_distance"] == 6


def test_verdict_thresholds_valid():
    cfg = load_config()
    v = cfg["verdict"]
    assert v["low_risk"]["min_p_true"] >= 0.7
    assert v["low_risk"]["max_edit_area_fraction"] <= 0.05
    assert v["low_risk"]["min_consistency"] >= 0.5
    assert v["high_risk"]["max_p_true"] <= 0.3
    assert v["high_risk"]["min_edit_mean_prob"] >= 0.7
    assert v["high_risk"]["max_consistency"] <= 0.2


def test_missing_config_raises_file_not_found(tmp_path: Path):
    non_existent = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(non_existent)


def test_invalid_config_schema(tmp_path: Path):
    bad_cfg = tmp_path / "bad_config.yaml"
    with open(bad_cfg, "w", encoding="utf-8") as f:
        yaml.dump({"incomplete": True}, f)
    with pytest.raises(ValueError, match="Missing required configuration section"):
        load_config(bad_cfg)
