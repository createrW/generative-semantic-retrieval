import pytest

from genrec.common.config import config_to_dict, load_config
from genrec.common.device import get_device
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything


def _write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return str(p)


def test_load_config_merges_dotlist_overrides(tmp_path):
    path = _write(
        tmp_path,
        "seed: 1\ndata_dir: data\noutput_dir: out\ntrain:\n  lr: 0.1\nname: ${data_dir}_x\n",
    )
    cfg = load_config(["--config", path, "train.lr=0.5", "seed=7"])
    assert cfg.seed == 7 and cfg.train.lr == 0.5
    assert config_to_dict(cfg)["name"] == "data_x"


def test_load_config_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(["--config", str(tmp_path / "missing.yaml")])
    with pytest.raises(ValueError, match="output_dir"):
        load_config(["--config", _write(tmp_path, "seed: 1\ndata_dir: d\n")])


def test_seed_device_logger():
    import torch

    seed_everything(3)
    a = torch.rand(2)
    seed_everything(3)
    assert torch.equal(a, torch.rand(2))
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in {"cpu", "cuda"}
    with pytest.raises(ValueError):
        get_device("tpu")
    assert get_logger("genrec.test").name == "genrec.test"
