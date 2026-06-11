from __future__ import annotations

import pytest
import torch

from dlm.train_common import save_limited_checkpoint


def test_save_limited_checkpoint_prunes_oldest_by_step(tmp_path):
    for step in range(4):
        save_limited_checkpoint(
            {"step": step},
            run_dir=tmp_path,
            prefix="flow",
            step=step,
            save_total_limit=2,
        )

    ckpts = sorted((tmp_path / "ckpt").glob("flow_step_*.pt"))
    assert [path.name for path in ckpts] == ["flow_step_00000002.pt", "flow_step_00000003.pt"]
    assert torch.load(ckpts[-1], map_location="cpu")["step"] == 3


def test_save_limited_checkpoint_allows_unlimited(tmp_path):
    for step in range(3):
        save_limited_checkpoint(
            {"step": step},
            run_dir=tmp_path,
            prefix="tae",
            step=step,
            save_total_limit=None,
        )

    ckpts = sorted((tmp_path / "ckpt").glob("tae_step_*.pt"))
    assert len(ckpts) == 3


def test_save_limited_checkpoint_rejects_non_positive_limit(tmp_path):
    with pytest.raises(ValueError, match="save_total_limit"):
        save_limited_checkpoint(
            {"step": 0},
            run_dir=tmp_path,
            prefix="flow",
            step=0,
            save_total_limit=0,
        )
