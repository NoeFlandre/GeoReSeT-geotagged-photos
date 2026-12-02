import importlib
import runpy
import sys

import pytest

from georeset_photos import cli


def test_no_arguments_lists_the_commands(capsys):
    cli.main([])
    out = capsys.readouterr().out
    assert out.startswith("usage: python -m georeset_photos <command> [options]")
    assert all(name in out for name in cli.COMMANDS)


def test_help_flag_lists_the_commands(capsys):
    cli.main(["--help"])
    assert "commands:" in capsys.readouterr().out


def test_unknown_command_is_an_error():
    with pytest.raises(SystemExit, match="unknown command 'nope'"):
        cli.main(["nope"])


def test_options_are_passed_to_a_command_that_takes_them(monkeypatch):
    seen = []
    monkeypatch.setattr(importlib.import_module("georeset_photos.fetch"), "main", seen.append)
    cli.main(["fetch", "--source", "flickr", "--workers", "2"])
    assert seen == [["--source", "flickr", "--workers", "2"]]


def test_a_command_without_options_runs_without_arguments(monkeypatch):
    called = []
    monkeypatch.setattr(
        importlib.import_module("georeset_photos.verify"), "main", lambda: called.append(True)
    )
    cli.main(["verify"])
    assert called == [True]


def test_a_command_without_options_refuses_them(monkeypatch):
    monkeypatch.setattr(
        importlib.import_module("georeset_photos.verify"), "main", lambda: pytest.fail("must not run")
    )
    with pytest.raises(SystemExit, match="takes no options: --source flickr"):
        cli.main(["verify", "--source", "flickr"])


def test_help_for_a_command_without_options(capsys):
    cli.main(["index", "--help"])
    assert capsys.readouterr().out == f"python -m georeset_photos index: {cli.COMMANDS['index'].summary}\n"


def test_help_for_a_command_with_options_is_its_own_parser(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["embed", "--help"])
    assert exit_info.value.code == 0
    assert "--source" in capsys.readouterr().out


def test_python_m_georeset_photos_lists_the_commands(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["georeset_photos"])
    runpy.run_module("georeset_photos", run_name="__main__", alter_sys=True)
    assert "commands:" in capsys.readouterr().out


def test_the_maps_command_takes_options():
    from georeset_photos import cli

    assert cli.COMMANDS["maps"].takes_options
