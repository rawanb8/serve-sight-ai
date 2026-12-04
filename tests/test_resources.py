import json

from utils import resources


def test_configured_environment_root_is_readable(tmp_path, monkeypatch):
    for relative in resources.READABILITY_PROBES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("readable", encoding="utf-8")
    monkeypatch.setattr(resources, "LOCAL_RESOURCE_CONFIG", tmp_path / "missing.json")
    monkeypatch.setenv("SERVESIGHT_DATA_ROOT", str(tmp_path))
    root, source = resources.resolve_data_root()
    assert root == tmp_path.resolve()
    assert source == "SERVESIGHT_DATA_ROOT"


def test_local_resource_config_persists_root_between_processes(tmp_path, monkeypatch):
    for relative in resources.READABILITY_PROBES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("readable", encoding="utf-8")
    config = tmp_path / "resource-config.json"
    config.write_text(json.dumps({"data_root": str(tmp_path)}), encoding="utf-8")
    monkeypatch.setattr(resources, "LOCAL_RESOURCE_CONFIG", config)
    monkeypatch.delenv("SERVESIGHT_DATA_ROOT", raising=False)
    root, source = resources.resolve_data_root()
    assert root == tmp_path.resolve()
    assert source == "local resource-config.json"


def test_unreadable_root_does_not_silently_resolve_to_another_drive(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "LOCAL_RESOURCE_CONFIG", tmp_path / "missing.json")
    monkeypatch.setenv("SERVESIGHT_DATA_ROOT", str(tmp_path / "missing"))
    root, message = resources.resolve_data_root()
    assert root == resources.cache_root()
    assert "Drive unavailable" in message
