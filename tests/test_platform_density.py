from georeset_photos import platform_density as density


def test_a_platform_reports_its_photos_cells_and_the_photos_above_the_cap():
    cells = [("flickr", 1)] + [("flickr", 2)] * 2 + [("flickr", 3)] * 1500
    stats = density.summarise(cells, cap=1000)["flickr"]
    assert stats["photos"] == 1503
    assert stats["cells"] == 3
    assert stats["max_per_cell"] == 1500
    assert stats["cells_over_cap"] == 1
    assert stats["photos_over_cap"] == 500


def test_each_platform_is_summarised_on_its_own():
    cells = [("flickr", 1), ("mapillary", 1), ("mapillary", 1)]
    stats = density.summarise(cells, cap=1000)
    assert stats["flickr"]["photos"] == 1
    assert stats["mapillary"]["photos"] == 2
    assert stats["mapillary"]["cells"] == 1


def test_the_report_has_one_row_per_platform_with_the_cap_columns():
    cells = [("flickr", 1), ("flickr", 1)]
    text = density.markdown(density.summarise(cells, cap=1))
    assert "| flickr | 2 | 1 | 2 | 1 | 1 |" in text


def test_the_charts_are_written_as_png_files_one_per_question(tmp_path):
    summary = density.summarise([("flickr", 1)] * 3 + [("mapillary", 1)] * 1500, cap=1000)
    names = density.write_charts(summary, tmp_path)
    assert names == ["photos_above_cap.png", "max_per_cell.png"]
    for name in names:
        assert (tmp_path / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
