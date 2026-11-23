from recovery import layout
from recovery.g5k import models


def test_each_model_publishes_its_captions_to_its_own_folder():
    assert models.PROFILES["qwen"].folder == f"captions/{layout.QWEN}"
    assert models.PROFILES["gemma"].folder == f"captions/{layout.GEMMA}"


def test_qwen_runs_in_the_qwen_environment_with_its_own_model_copy():
    qwen = models.PROFILES["qwen"]
    assert qwen.venv == "georeset-qwen-env"
    assert qwen.model == "georeset-qwen-model"
    assert qwen.prepare == "georeset/scripts/g5k/prepare_qwen.sh"


def test_each_model_is_named_for_the_worker_command():
    assert {name: profile.name for name, profile in models.PROFILES.items()} == {
        "qwen": "qwen",
        "gemma": "gemma",
    }
