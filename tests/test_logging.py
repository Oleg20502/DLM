from __future__ import annotations

import json

from dlm.config import ExperimentConfig
from dlm.train_common import JsonlLogger, resolve_run_dir


def test_jsonl_logger_writes_config_and_events(tmp_path):
    cfg = ExperimentConfig()
    cfg.train.run_dir = str(tmp_path)
    cfg.logging.backends = ["jsonl"]
    logger = JsonlLogger(tmp_path, rank=0)
    logger.write_config(cfg)
    logger.log({"event": "train", "step": 3, "loss": 1.25})
    logger.close()

    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["logging"]["backends"] == ["jsonl"]
    rows = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["event"] == "train"
    assert rows[0]["step"] == 3
    assert rows[0]["loss"] == 1.25


def test_resolve_run_dir_uses_runs_dir_and_run_name(tmp_path):
    cfg = ExperimentConfig()
    cfg.train.runs_dir = str(tmp_path / "runs")
    cfg.train.run_dir = None
    cfg.logging.run_name = "flow_trial_01"

    assert resolve_run_dir(cfg) == tmp_path / "runs" / "flow_trial_01"


def test_resolve_run_dir_keeps_explicit_run_dir(tmp_path):
    cfg = ExperimentConfig()
    cfg.train.runs_dir = str(tmp_path / "runs")
    cfg.train.run_dir = str(tmp_path / "custom")
    cfg.logging.run_name = "flow_trial_01"

    assert resolve_run_dir(cfg) == tmp_path / "custom"
