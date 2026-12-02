import ast
import inspect
from pathlib import Path

import huggingface_hub
import pytest
from fakes import FakeHub
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, HfFileSystem, hf_hub_download

import georeset_photos
from georeset_photos import hub

PAIRS = [(hub.HubApi, HfApi), (hub.HubFs, HfFileSystem)]


def _methods(protocol: type) -> list[str]:
    return [
        name
        for name, value in vars(protocol).items()
        if inspect.isfunction(value) and not name.startswith("_")
    ]


def _params(function) -> list[str]:
    return [name for name in inspect.signature(function).parameters if name != "self"]


@pytest.mark.parametrize(("protocol", "real"), PAIRS)
def test_every_protocol_method_exists_on_the_real_client(protocol, real):
    for name in _methods(protocol):
        assert inspect.isfunction(getattr(real, name, None)), f"{real.__name__}.{name} is missing"


@pytest.mark.parametrize(("protocol", "real"), PAIRS)
def test_the_real_method_accepts_every_parameter_the_protocol_passes(protocol, real):
    for name in _methods(protocol):
        real_params = inspect.signature(getattr(real, name)).parameters
        takes_any_keyword = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in real_params.values())
        for param in _params(getattr(protocol, name)):
            assert param in real_params or takes_any_keyword, f"{real.__name__}.{name} has no {param}"


def test_the_fake_hub_has_the_same_methods_and_parameters_as_the_protocols():
    for protocol in (hub.HubApi, hub.HubFs):
        for name in _methods(protocol):
            assert _params(getattr(FakeHub, name)) == _params(getattr(protocol, name)), name


def test_commit_operations_take_the_arguments_the_package_passes():
    assert {"path_in_repo", "path_or_fileobj"} <= set(inspect.signature(CommitOperationAdd).parameters)
    assert "path_in_repo" in inspect.signature(CommitOperationDelete).parameters


def test_hf_hub_download_takes_the_arguments_the_landscape_step_passes():
    params = list(inspect.signature(hf_hub_download).parameters)
    assert params[:2] == ["repo_id", "filename"]
    assert {"repo_type", "token", "local_dir"} <= set(params)


def test_every_huggingface_hub_name_the_package_imports_exists():
    names: set[str] = set()
    for path in Path(georeset_photos.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module == "huggingface_hub":
                names |= {alias.name for alias in node.names}
    assert names
    assert all(hasattr(huggingface_hub, name) for name in names), sorted(
        n for n in names if not hasattr(huggingface_hub, n)
    )
