"""Which model is loaded by default. Offline: the Hugging Face calls are replaced."""

from functools import partial

import pytest

from impresso_pipelines.langident import langident_pipeline as module
from impresso_pipelines.langident import LangIdentPipeline


@pytest.fixture
def requested(monkeypatch):
    """Records the downloads from a repository with two model versions."""
    calls = []

    def download(repo_id, filename, revision, local_files_only):
        calls.append((repo_id, filename, revision))
        return filename

    files = ["langident-v1.0.0.bin", "langident-v1.1.0.bin", "README.md"]
    monkeypatch.setattr(module, "list_repo_files", lambda repo, revision: files)
    monkeypatch.setattr(module, "hf_hub_download", download)
    monkeypatch.setattr(module.floret, "load_model", lambda path: None)
    return calls


def test_default_is_pinned(requested):
    LangIdentPipeline()
    LangIdentPipeline(local_files_only=True)
    expected = (module.DEFAULT_REPO_ID, module.DEFAULT_MODEL_ID, module.DEFAULT_REVISION)
    assert requested == [expected, expected]


@pytest.mark.parametrize("revision", ["main", "v1.1.0"])
def test_revision_selects_its_newest_model(requested, revision):
    LangIdentPipeline(revision=revision)
    assert requested[0][1:] == ("langident-v1.1.0.bin", revision)


def test_other_repository_selects_its_newest_model(requested):
    LangIdentPipeline(repo_id="org/other")
    assert requested == [("org/other", "langident-v1.1.0.bin", "main")]


def test_explicit_model(requested):
    LangIdentPipeline(model_id="langident-v1.1.0.bin", revision="v1.1.0")
    assert requested[0][1:] == ("langident-v1.1.0.bin", "v1.1.0")


def test_default_loads_offline_from_a_cache_filled_as_main(tmp_path, monkeypatch):
    """Existing caches know the pinned commit only under the name "main"."""
    repo = tmp_path / ("models--" + module.DEFAULT_REPO_ID.replace("/", "--"))
    snapshot = repo / "snapshots" / module.DEFAULT_REVISION
    snapshot.mkdir(parents=True)
    (snapshot / module.DEFAULT_MODEL_ID).write_bytes(b"model")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(module.DEFAULT_REVISION)

    loaded = []
    monkeypatch.setattr(
        module,
        "hf_hub_download",
        partial(module.hf_hub_download, cache_dir=str(tmp_path)),
    )
    monkeypatch.setattr(module.floret, "load_model", loaded.append)
    LangIdentPipeline(local_files_only=True)
    assert loaded == [str(snapshot / module.DEFAULT_MODEL_ID)]
