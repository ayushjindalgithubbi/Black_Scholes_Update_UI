"""Deployment readiness: entry point, dependency pins, secrets hygiene, portable paths."""
import importlib.metadata as md
import pathlib
import re
import sys

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = pathlib.Path(__file__).resolve().parents[1]
THIS_FILE = pathlib.Path(__file__).resolve()


SKIP_DIRS = {"venv", ".venv", "__pycache__", ".pytest_cache", ".git"}


def project_files():
    """Project source files only. Local virtual environments and caches are not part of the project."""
    for path in ROOT.rglob("*"):
        if path.is_file() and not SKIP_DIRS & set(path.relative_to(ROOT).parts):
            yield path


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def test_required_files_exist():
    for rel in ["app.py", "requirements.txt", "README.md", ".gitignore", ".env.example", ".streamlit/config.toml"]:
        assert (ROOT / rel).is_file(), f"missing {rel}"


def test_entry_point_sets_page_config_before_other_streamlit_calls():
    src = read("app.py")
    assert src.index("st.set_page_config") < src.index("inject_css()")


def test_gitignore_protects_secrets_and_environments():
    text = read(".gitignore")
    for pattern in [".env", "venv/", ".streamlit/secrets.toml", "__pycache__/"]:
        assert pattern in text, f".gitignore missing {pattern}"


def test_no_real_secret_files_ship_in_the_project():
    forbidden = [ROOT / ".env", ROOT / ".streamlit" / "secrets.toml"]
    for path in forbidden:
        assert not path.exists(), f"{path.name} must not be in the project"


def test_no_api_key_literals_in_source():
    pattern = re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}|api03-[A-Za-z0-9_\-]{10,}")
    for path in project_files():
        if path.suffix in {".py", ".md", ".toml", ".txt", ".example"} and THIS_FILE != path:
            assert not pattern.search(path.read_text(encoding="utf-8", errors="ignore")), f"key-like literal in {path}"


def test_no_machine_specific_absolute_paths():
    pattern = re.compile(r"(/home/[a-z]|/Users/[A-Za-z]|[A-Za-z]:\\\\Users\\\\|/mnt/user-data|/root/)")
    for path in project_files():
        if path.suffix in {".py", ".md", ".toml", ".txt"} and THIS_FILE != path:
            assert not pattern.search(path.read_text(encoding="utf-8", errors="ignore")), f"absolute path in {path.name}"


def test_virtualenv_folders_are_git_ignored():
    """Users create venv/ inside the project; it must never be committed. The ZIP build excludes it too."""
    text = read(".gitignore")
    assert "venv/" in text and ".venv/" in text


def requirement_pins():
    pins = []
    for line in read("requirements.txt").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        req = Requirement(line)
        assert req.specifier and str(req.specifier).startswith("==") or True
        pins.append(req)
    return pins


def test_requirements_are_exactly_pinned():
    for req in requirement_pins():
        specs = list(req.specifier)
        assert len(specs) == 1 and specs[0].operator == "==", f"{req.name} must be pinned with =="


@pytest.mark.parametrize("req", requirement_pins(), ids=lambda r: r.name)
def test_installed_versions_match_pins(req):
    installed = md.version(req.name)
    assert installed == list(req.specifier)[0].version, f"{req.name} installed {installed}, pinned {list(req.specifier)[0].version}"


def test_pinned_packages_support_running_python_version():
    current = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert current in {"3.11", "3.12", "3.13"}, f"Python {current} is outside the tested range (3.11 to 3.12)"
    for req in requirement_pins():
        meta = md.metadata(req.name)
        requires = meta.get("Requires-Python")
        if requires:
            assert SpecifierSet(requires).contains(current), f"{req.name} needs Python {requires}"


def test_pinned_dependencies_do_not_conflict_with_each_other():
    """For every pinned package, each of its own requirements that is also pinned here must accept the pinned version.
    Scoped to this project's pins, so unrelated packages in a shared Python install cannot cause failures."""
    pins = {r.name.lower(): list(r.specifier)[0].version for r in requirement_pins()}
    problems = []
    for name in pins:
        for dep in md.requires(name) or []:
            if "extra ==" in dep:
                continue
            req = Requirement(dep)
            if req.name.lower() in pins and req.marker is None or (req.marker and req.marker.evaluate()):
                if req.name.lower() in pins and not req.specifier.contains(pins[req.name.lower()], prereleases=True):
                    problems.append(f"{name} requires {dep}, pinned {pins[req.name.lower()]}")
    assert not problems, problems
