import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))  # subprocess tests import tool.scripts


@pytest.fixture
def dataset(tmp_path):
    d = tmp_path / "houston_white_oak_bayou"
    (d / "sr").mkdir(parents=True)
    return d


@pytest.fixture
def make_config(dataset):
    def make(text="dataset: ..\n"):
        cfg = dataset / "sr" / "config.yaml"
        cfg.write_text(text, encoding="utf-8")
        return cfg

    return make
