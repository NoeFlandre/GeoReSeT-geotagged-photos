import re
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
BASE_IMAGE = {"gradio", "spaces"}  # the Space's base image installs these, at sdk_version and its own pin


def test_the_requirements_leave_the_base_images_packages_to_it():
    lines = [line for line in REQUIREMENTS.read_text().splitlines() if line and not line.startswith("#")]
    names = {re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0].lower() for line in lines}
    assert names and not names & BASE_IMAGE
