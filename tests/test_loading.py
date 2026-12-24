"""load_checkpoint runs no code from the file unless the file is trusted."""

import os

import pytest
import torch
from omegaconf import OmegaConf

from timessm import load_checkpoint


class Payload:
    def __reduce__(self):
        return (os.system, ("echo unpickled",))


def save(tmp_path, model, **extra):
    path = tmp_path / "m.ckpt"
    torch.save({"state_dict": {"model." + k: v for k, v in model.state_dict().items()}, **extra}, path)
    return str(path)


def test_weights_load_by_default(tmp_path):
    model = torch.nn.Linear(3, 2)
    loaded = load_checkpoint(torch.nn.Linear(3, 2), save(tmp_path, model))
    assert torch.equal(loaded.weight, model.weight) and torch.equal(loaded.bias, model.bias)


def test_code_is_refused_unless_trusted(tmp_path):
    path = save(tmp_path, torch.nn.Linear(3, 2), extra=Payload())
    with pytest.raises(Exception, match="Weights only load failed"):
        load_checkpoint(torch.nn.Linear(3, 2), path)


def test_trusted_reads_lightning_hyperparameters(tmp_path):
    model = torch.nn.Linear(3, 2)
    path = save(tmp_path, model, hyper_parameters={"cfg": OmegaConf.create({"d_model": 3})})
    with pytest.raises(Exception, match="Weights only load failed"):
        load_checkpoint(torch.nn.Linear(3, 2), path)
    assert torch.equal(load_checkpoint(torch.nn.Linear(3, 2), path, trusted=True).weight, model.weight)
