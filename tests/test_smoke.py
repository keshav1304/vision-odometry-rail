from railvo.paths import REPO_ROOT, get_path


def test_paths_resolve_inside_repo():
    assert get_path("osdar23").is_relative_to(REPO_ROOT)


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("RAILVO_OSDAR23", str(tmp_path))
    assert get_path("osdar23") == tmp_path
