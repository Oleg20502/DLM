from pathlib import Path

import pytest

from dlm.config import load_config


def test_load_config_rejects_unknown_nested_key_with_suggestion(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "tae:\n"
        "  latent_normalize: true\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=r"'tae\.latent_normalize'.*'tae\.normalize_latent'",
    ):
        load_config(config_path)


def test_load_config_rejects_unknown_top_level_key(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("unknown_section: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"'unknown_section'"):
        load_config(config_path)


@pytest.mark.parametrize("config_path", sorted(Path("configs").glob("*.yaml")))
def test_repository_config_has_no_unknown_keys(config_path):
    load_config(config_path)
