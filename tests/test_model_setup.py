"""`cardinal setup`: both pinned models, verified by hash. No network: download is faked."""

import hashlib

from cardinal import doc_model, model_setup


def test_track_b_is_pinned_with_every_file_cardinal_loads():
    entry = model_setup.model_entry(model_setup.TRACK_B_MODEL_ID)
    assert len(entry["revision"]) == 40
    names = set(entry["files"])
    assert {doc_model.SAFETENSORS, doc_model.CARDINAL_CONFIG, *doc_model.TOKENIZER_FILES} == names


def test_track_b_goes_where_read_and_captions_look(tmp_path, monkeypatch):
    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path))
    assert model_setup.local_model_dir(model_setup.TRACK_B_MODEL_ID) == doc_model.model_dir()


def test_setup_downloads_then_verifies_each_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path))
    fake = {"a.json": b'{"x": 1}', "b.bin": b"\x00\x01"}
    manifest = {"models": {"org/good": {"revision": "r" * 40, "files": {
        name: {"sha256": hashlib.sha256(data).hexdigest()} for name, data in fake.items()}}}}
    monkeypatch.setattr(model_setup, "load_manifest", lambda: manifest)

    def download(model_id):
        folder = model_setup.local_model_dir(model_id)
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in fake.items():
            (folder / name).write_bytes(data)
        return folder

    monkeypatch.setattr(model_setup, "download", download)
    assert model_setup.run_setup(("org/good",)) == 0
    assert "Verified 2 files" in capsys.readouterr().out
    assert model_setup.run_setup(("org/good",)) == 0  # second run: nothing to do
    assert "already set up" in capsys.readouterr().out


def test_a_swapped_file_fails_setup(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path))
    manifest = {"models": {"org/bad": {"revision": "r" * 40,
                                       "files": {"w.bin": {"sha256": "0" * 64}}}}}  # fmt: skip
    monkeypatch.setattr(model_setup, "load_manifest", lambda: manifest)

    def download(model_id):
        folder = model_setup.local_model_dir(model_id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "w.bin").write_bytes(b"not the pinned file")
        return folder

    monkeypatch.setattr(model_setup, "download", download)
    assert model_setup.run_setup(("org/bad",)) == 1
    assert "sha256 mismatch for w.bin" in capsys.readouterr().out
