from railvo.paths import REPO_ROOT, get_path


def test_paths_resolve_inside_repo():
    assert get_path("railbench").is_relative_to(REPO_ROOT)


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("RAILVO_RAILBENCH", str(tmp_path))
    assert get_path("railbench") == tmp_path
