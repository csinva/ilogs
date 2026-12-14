"""ILOGS_DEVICE and the backend order (api._backend): CUDA, then the Mac's Metal GPU, then the CPU; a GPU machine never
falls to a slower engine unless asked."""
import pytest

from ilogs import api, mac


@pytest.fixture
def machine(monkeypatch):
    def set_(cuda, mps):
        import torch
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(mac, "available", lambda: mps)
    return set_


@pytest.mark.parametrize("cuda,mps,want", [(True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"), (True, True, "cuda")])
def test_auto_order(machine, monkeypatch, cuda, mps, want):
    monkeypatch.delenv("ILOGS_DEVICE", raising=False)
    machine(cuda, mps)
    assert api._backend() == want


def test_explicit_device(machine, monkeypatch):
    machine(True, False)
    for dev, want in (("cpu", "cpu"), ("CUDA", "cuda"), ("mps", None), ("auto", "cuda"), ("", "cuda")):
        monkeypatch.setenv("ILOGS_DEVICE", dev)
        assert api._backend() == want, dev
    monkeypatch.setenv("ILOGS_DEVICE", "tpu")
    with pytest.raises(ValueError, match="ILOGS_DEVICE"):
        api._backend()


def test_device_env_is_allowed(monkeypatch):
    for k in ("ILOGS_DEVICE", "ILOGS_CPU_RAM_GB", "ILOGS_MAC_KV_GB", "ILOGS_MAC_CACHE"):
        monkeypatch.setenv(k, "1")
    api._check_env()  # byte-neutral settings: the API must not refuse them as research flags
