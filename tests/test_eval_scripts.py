"""CPU-safe tests for the standalone evaluation scripts and helpers.

These avoid loading GPT-2 / running MAUVE (unavailable in the local test env):
they only exercise checkpoint discovery, metric writing and the generation
sample-dump plumbing, all of which are pure I/O.
"""

from __future__ import annotations

import json

import pytest

from dlm.config import ExperimentConfig
from dlm.eval_common import resolve_checkpoint, write_eval_metrics
from dlm.gen_eval import _maybe_dump_samples, dump_generation_samples


def test_dump_generation_samples_writes_jsonl(tmp_path):
    dest = tmp_path / "nested" / "samples.jsonl"
    p_text = ["ref a", "ref b"]
    q_text = ["gen a", "gen b"]
    q_tokens = [[1, 2, 3], [4, 5]]

    out = dump_generation_samples(dest, p_text, q_text, q_tokens, step=7)
    assert out == dest
    assert dest.is_file()

    records = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0] == {
        "index": 0,
        "reference": "ref a",
        "generated": "gen a",
        "num_tokens": 3,
        "step": 7,
    }
    assert records[1]["num_tokens"] == 2
    assert records[1]["step"] == 7


def test_dump_generation_samples_omits_step_when_none(tmp_path):
    dest = tmp_path / "samples.jsonl"
    dump_generation_samples(dest, ["r"], ["g"], [[1]])
    record = json.loads(dest.read_text(encoding="utf-8").splitlines()[0])
    assert "step" not in record


def test_maybe_dump_samples_disabled_by_default(tmp_path):
    cfg = ExperimentConfig()
    assert cfg.gen_eval.dump_samples is False
    dest = tmp_path / "samples.jsonl"
    _maybe_dump_samples(cfg, ["r"], ["g"], [[1]], dest, None)
    assert not dest.exists()


def test_maybe_dump_samples_uses_dump_path_when_enabled(tmp_path):
    cfg = ExperimentConfig()
    cfg.gen_eval.dump_samples = True
    dest = tmp_path / "samples.jsonl"
    _maybe_dump_samples(cfg, ["r"], ["g"], [[1, 2]], dest, 3)
    assert dest.is_file()
    record = json.loads(dest.read_text(encoding="utf-8").splitlines()[0])
    assert record["num_tokens"] == 2
    assert record["step"] == 3


def test_maybe_dump_samples_prefers_configured_path(tmp_path):
    cfg = ExperimentConfig()
    cfg.gen_eval.dump_samples = True
    configured = tmp_path / "configured.jsonl"
    cfg.gen_eval.dump_samples_path = str(configured)
    fallback = tmp_path / "fallback.jsonl"
    _maybe_dump_samples(cfg, ["r"], ["g"], [[1]], fallback, None)
    assert configured.is_file()
    assert not fallback.exists()


def test_maybe_dump_samples_warns_without_path(tmp_path):
    cfg = ExperimentConfig()
    cfg.gen_eval.dump_samples = True
    with pytest.warns(UserWarning):
        _maybe_dump_samples(cfg, ["r"], ["g"], [[1]], None, None)


def test_resolve_checkpoint_explicit(tmp_path):
    ckpt = tmp_path / "custom.pt"
    ckpt.write_bytes(b"x")
    assert resolve_checkpoint(tmp_path, "flow", str(ckpt)) == ckpt


def test_resolve_checkpoint_explicit_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path, "flow", str(tmp_path / "nope.pt"))


def test_resolve_checkpoint_newest(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    for step in (10, 200, 30):
        (ckpt_dir / f"flow_step_{step:08d}.pt").write_bytes(b"x")
    # A different prefix must not be selected.
    (ckpt_dir / "tae_step_00009999.pt").write_bytes(b"x")
    resolved = resolve_checkpoint(tmp_path, "flow", None)
    assert resolved.name == "flow_step_00000200.pt"


def test_resolve_checkpoint_none_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path, "flow", None)


def test_write_eval_metrics_default_path(tmp_path):
    metrics = {"val_ce": 1.25, "val_acc": 0.5}
    dest = write_eval_metrics(tmp_path, metrics, "ar")
    assert dest == tmp_path / "eval_ar.json"
    assert json.loads(dest.read_text(encoding="utf-8")) == metrics


def test_write_eval_metrics_explicit_output(tmp_path):
    out = tmp_path / "sub" / "out.json"
    dest = write_eval_metrics(tmp_path, {"a": 1}, "flow", output=str(out))
    assert dest == out
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 1}
