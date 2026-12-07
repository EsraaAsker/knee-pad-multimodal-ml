"""Structural tests: the scripts parse, stay portable and the README is present."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def scripts():
    return sorted(ROOT.glob("code/**/*.py"))


def test_every_script_parses():
    found = scripts()
    assert len(found) >= 8, "expected the full code/ tree"
    for path in found:
        ast.parse(path.read_text(), filename=str(path))


def test_scripts_have_no_hardcoded_home_paths():
    for path in scripts():
        text = path.read_text()
        assert "/home/" not in text, f"{path.relative_to(ROOT)} hardcodes an absolute home path"
        assert "/Users/" not in text, f"{path.relative_to(ROOT)} hardcodes an absolute home path"


def test_entry_points_read_their_paths_from_the_environment():
    joined = "\n".join(p.read_text() for p in scripts())
    for variable in ("KNEEPAD_DATA", "KNEEPAD_OUT"):
        assert variable in joined, f"the scripts should read {variable} from the environment"


def test_readme_starts_with_a_title_and_documents_the_protocol():
    text = (ROOT / "README.md").read_text()
    assert text.lstrip().startswith("# "), "the README must open with an H1 title"
    for section in ("## Overview", "## Data Setup", "## Models", "## Citation"):
        assert section in text
    assert "KneE-PAD" in text


def test_requirements_list_the_modelling_stack():
    requirements = (ROOT / "requirements.txt").read_text().lower()
    for package in ("numpy", "pandas", "scikit-learn", "torch"):
        assert package in requirements
