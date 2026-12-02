import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # lets the repo-root `pytest` run these without installing
from srm import Network, Scenario  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return yaml.safe_load((ROOT / "configs" / "toy_line.yaml").read_text())


@pytest.fixture(scope="session")
def net(cfg):
    return Network.from_config(cfg)


@pytest.fixture(scope="session")
def scenario(net, cfg):
    return Scenario.from_config(net, cfg["scenario"])
