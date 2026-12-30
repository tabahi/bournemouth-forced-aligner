"""hub.py: a cached model that was replaced under its name is downloaded again."""

import json
import warnings

import pytest

from bournemouth_aligner import hub


def _model(path, experiment):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"training": {"experiment": experiment}}))
    (path / "model.safetensors").write_bytes(b"")
    return str(path)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """`cache(cached_run, hub_run)` -> (path cached, path on the Hub, list of downloads)."""
    monkeypatch.setattr(hub, "model_search_dirs", lambda: ())

    def make(cached_run, hub_run):
        old, new, calls = _model(tmp_path / "old", cached_run), None, []
        if hub_run:
            new = _model(tmp_path / "new", hub_run)

        def download(repo_id, names, **kwargs):
            calls.append(repo_id)
            if new is None:
                raise ConnectionError("no network")
            return new
        monkeypatch.setattr(hub, "cached", lambda *a, **k: old)
        monkeypatch.setattr(hub, "download", download)
        return old, new, calls
    return make


@pytest.mark.parametrize("name, run", [("mbfa-latin", "ma04a"), ("mbfa-abjad", "mp01a")])
def test_replaced_model_is_downloaded_again(cache, name, run):
    _, new, calls = cache(run, "newer")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert hub.resolve_model(name) == new
    assert calls == [f"Tabahi/{name}"]


@pytest.mark.parametrize("name, run", [("mbfa-latin", "ma06a"), ("mbfa-abjad", "mp02a"),
                                       ("mbfa-cjk", "ma04a"), ("someone/mbfa-latin", "ma04a")])
def test_other_cached_models_are_left_alone(cache, name, run):
    old, _, calls = cache(run, "newer")
    assert hub.resolve_model(name) == old
    assert calls == []


def test_a_pinned_revision_is_kept(cache):
    old, _, calls = cache("ma04a", "newer")
    assert hub.resolve_model("mbfa-latin", revision="abc") == old
    assert calls == []


@pytest.mark.parametrize("hub_run", [None, "ma04a"])     # no network | offline mode: the same copy
def test_offline_the_old_copy_is_used_with_a_warning(cache, hub_run):
    old, _, _ = cache("ma04a", hub_run)
    with pytest.warns(UserWarning, match="old Tabahi/mbfa-latin"):
        assert hub.resolve_model("mbfa-latin") == old
