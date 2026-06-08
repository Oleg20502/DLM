from __future__ import annotations

import json

from dlm.config import ExperimentConfig
from dlm.train_common import JsonlLogger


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
