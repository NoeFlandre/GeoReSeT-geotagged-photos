from pathlib import Path

from recovery import config


def test_audit_root_defaults_to_current_folder(monkeypatch):
    monkeypatch.delenv("AUDIT_ROOT", raising=False)
    assert config.audit_root() == Path(".")


def test_audit_root_reads_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIT_ROOT", str(tmp_path))
    assert config.audit_root() == tmp_path


def test_work_root_defaults_and_reads_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("RECOVERY_ROOT", raising=False)
    assert config.work_root() == Path("recovery_work")
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path))
    assert config.work_root() == tmp_path


def test_hf_token_is_read_from_environment_only(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert config.hf_token() is None
    monkeypatch.setenv("HF_TOKEN", "hf_example")
    assert config.hf_token() == "hf_example"
