from recovery import layout
from recovery.g5k import models


def test_gemma_publishes_its_captions_to_its_model_folder():
    assert models.PROFILES["gemma"].folder == f"captions/{layout.GEMMA}"


def test_each_model_is_named_for_the_worker_command():
    assert {name: profile.name for name, profile in models.PROFILES.items()} == {"gemma": "gemma"}
