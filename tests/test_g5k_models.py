from georeset_photos import layout
from georeset_photos.g5k import models


def test_each_captioner_publishes_its_captions_to_its_model_folder():
    assert models.PROFILES["gemma"].folder == f"captions/{layout.GEMMA}"
    assert models.PROFILES["lfm"].folder == f"captions/{layout.LFM}"


def test_lfm_runs_in_its_own_environment_with_the_model_in_it():
    lfm = models.PROFILES["lfm"]
    assert lfm.venv == "georeset-lfm-env" and lfm.model == "georeset-lfm-env/model"
    assert lfm.project == "scripts/g5k/lfm-env" and lfm.model_file == "src/georeset_photos/lfm.txt"


def test_each_captioner_is_named_for_the_worker_command():
    assert {name: profile.name for name, profile in models.PROFILES.items()} == {
        "gemma": "gemma",
        "lfm": "lfm",
        "lfm-embed": "lfm-embed",
    }
