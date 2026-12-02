import json

import pytest

from recovery import assets_rename, layout


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("flickr_counts.png", "photos_counts_flickr.png"),
        ("flickr_pca.png", "photos_pca_flickr.png"),
        ("caption_pca_flickr.png", "captions_gemma_pca_flickr.png"),
        ("caption_pca_flickr.json", "captions_gemma_pca_flickr.json"),
        ("caption_pca_lfm_flickr.png", "captions_lfm_pca_flickr.png"),
        ("caption_pca_lfm_flickr.json", "captions_lfm_pca_flickr.json"),
        ("landscape_score_flickr.jpg", "scores_landscape_flickr.jpg"),
    ],
)
def test_each_old_pattern_has_its_new_name(old, new):
    assert assets_rename.new_name(old) == new


def test_names_outside_the_old_patterns_are_left_alone():
    assert assets_rename.new_name("README.md") is None
    assert assets_rename.new_name("photos_counts_flickr.png") is None


def test_plan_lists_only_the_renamed_names_in_order():
    names = ["README.md", "flickr_pca.png", "flickr_counts.png"]
    assert assets_rename.plan(names) == [
        ("flickr_counts.png", "photos_counts_flickr.png"),
        ("flickr_pca.png", "photos_pca_flickr.png"),
    ]


def test_a_gemma_caption_report_gains_its_metadata():
    report = {"variance": [0.5, 0.3, 0.2], "high": [[1]], "low": [[0]]}
    data = assets_rename.rewrite_report(json.dumps(report).encode(), "caption_pca_flickr.json")
    rewritten = json.loads(data)
    assert rewritten["source"] == "flickr"
    assert rewritten["model"] == layout.GEMMA
    assert rewritten["variance"] == report["variance"]
    assert rewritten["cell_resolution"] == 4
    assert rewritten["full_count"] == 100


def test_an_lfm_caption_report_names_the_lfm_model():
    data = assets_rename.rewrite_report(b'{"variance": []}', "caption_pca_lfm_wildobs.json")
    assert json.loads(data)["model"] == layout.LFM
    assert json.loads(data)["source"] == "wildobs"


def test_other_files_are_copied_unchanged():
    assert assets_rename.rewrite_report(b"\x89PNG", "flickr_counts.png") == b"\x89PNG"
