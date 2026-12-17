"""Cardinal must not open a network socket at runtime."""

import os
import socket
import urllib.request

import pytest
from test_cardinal_synthetic import make_library

from cardinal import cli, embed, indexer, offline


@pytest.fixture
def network_attempts(monkeypatch):
    """Record every blocked attempt, even ones a library catches and hides."""
    attempts = []
    original = offline.NetworkBlockedError.__init__

    def record(self, *args):
        attempts.append(args)
        original(self, *args)

    monkeypatch.setattr(offline.NetworkBlockedError, "__init__", record)
    return attempts


def test_guard_blocks_inet_sockets(network_attempts):
    with offline.no_network():
        with pytest.raises(offline.NetworkBlockedError):
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        with pytest.raises(offline.NetworkBlockedError):
            socket.create_connection(("example.com", 80))
        with pytest.raises(offline.NetworkBlockedError):
            urllib.request.urlopen("http://example.com", timeout=1)
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        # Local IPC stays allowed.
        a, b = socket.socketpair(socket.AF_UNIX)
        a.close(), b.close()
    assert len(network_attempts) >= 3
    socket.socket(socket.AF_INET).close()  # restored afterwards


def _tiny_siglip_dir(tmp_path):
    """A random, tiny SigLIP saved locally: real transformers loading, no download."""
    import sentencepiece as spm
    from transformers import SiglipConfig, SiglipImageProcessor, SiglipModel, SiglipTokenizer

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(list(embed.ZERO_SHOT_LABELS.values()) * 20))
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp_path / "spm"),
        vocab_size=40,
        model_type="unigram",
        minloglevel=2,
        hard_vocab_limit=False,
    )
    tokenizer = SiglipTokenizer(vocab_file=str(tmp_path / "spm.model"), model_max_length=16)
    config = SiglipConfig(
        text_config={
            "vocab_size": len(tokenizer),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "max_position_embeddings": 16,
            "projection_size": 32,
            "pad_token_id": tokenizer.pad_token_id,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 32,
            "patch_size": 8,
        },
    )
    folder = tmp_path / "tiny-siglip"
    SiglipModel(config).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    SiglipImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
    return folder


def test_index_opens_no_socket(tmp_path, monkeypatch, network_attempts):
    model_dir = _tiny_siglip_dir(tmp_path)
    library = tmp_path / "library"
    expected = make_library(library)
    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        indexer, "load_default_embedder", lambda: embed.load_siglip(model_dir, device="cpu")
    )

    assert cli.main(["index", str(library)]) == 0

    assert network_attempts == []
    assert (tmp_path / "home" / "index" / "2026.lance").exists()
    assert expected["photos"] > 0


def test_cards_open_no_socket(tmp_path, monkeypatch, network_attempts):
    from test_cardinal_cards import DIM, AxisEmbedder, library_2026

    from cardinal import store, themes

    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path / "home"))
    library = tmp_path / "library"
    library.mkdir()
    store.write_year(2026, library_2026(library), DIM, library)
    monkeypatch.setattr(themes, "load_embedder", AxisEmbedder)

    # --places too: the city lookup reads the bundled file, never a web service.
    assert cli.main(["cards", "--places"]) == 0

    assert network_attempts == []
    assert len(list((tmp_path / "home" / "out" / "cards").glob("*.png"))) >= 7


def test_read_and_ask_open_no_socket(tmp_path, monkeypatch, network_attempts, capsys):
    from test_cardinal_read import TEXT, make_pdf, tiny_model_dir

    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path / "home"))
    folder = tiny_model_dir(tmp_path)
    # The default model folder, so the test also covers how Cardinal finds it.
    (tmp_path / "home" / "models").mkdir(parents=True)
    folder.rename(tmp_path / "home" / "models" / "track-b")
    path = tmp_path / "doc.pdf"
    make_pdf(path, [TEXT, None])

    assert cli.main(["read", str(path), "--device", "cpu", "--max-new-tokens", "3"]) == 0
    assert cli.main(["ask", "What is a cardinal?", "--device", "cpu",
                     "--max-new-tokens", "3"]) == 0  # fmt: skip

    assert network_attempts == []
    assert "Read 2 page(s)" in capsys.readouterr().out


def test_documentary_and_trailer_open_no_socket(tmp_path, monkeypatch, network_attempts):
    from test_cardinal_cards import DIM, AxisEmbedder, library_2026

    from cardinal import config, store, themes

    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path / "home"))
    library = tmp_path / "library"
    library.mkdir()
    store.write_year(2026, library_2026(library), DIM, library)
    monkeypatch.setattr(themes, "load_embedder", AxisEmbedder)
    settings = {**config.load()}
    settings["film"] = {**settings["film"], "width": 320, "height": 180}  # fast
    monkeypatch.setattr(config, "load", lambda: settings)

    assert cli.main(["documentary", "--places", "--query", "the ocean"]) == 0
    assert cli.main(["trailer", "--style", "retro"]) == 0

    assert network_attempts == []
    assert len(list((tmp_path / "home" / "out" / "film").glob("*.mp4"))) == 2


def _local_get(port: int, path: str, host: str = "127.0.0.1") -> bytes:
    """An HTTP GET through the C-level socket, which the guard does not wrap.

    The guard is process-wide, so the test's own client must go around it.
    """
    import _socket

    client = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    client.settimeout(10)
    client.connect(("127.0.0.1", port))
    client.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
                   .encode())
    chunks = []
    while chunk := client.recv(65536):
        chunks.append(chunk)
    client.close()
    return b"".join(chunks)


def test_serve_listens_on_loopback_only(tmp_path, monkeypatch, network_attempts):
    import threading

    from cardinal import serve

    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path / "home"))
    with offline.no_network(loopback_listener=True):
        # Any other address, any outbound connection and any name lookup still fail.
        with pytest.raises(offline.NetworkBlockedError):
            socket.socket(socket.AF_INET, socket.SOCK_STREAM).bind(("0.0.0.0", 0))
        with pytest.raises(offline.NetworkBlockedError):
            socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("127.0.0.1", 9))
        with pytest.raises(offline.NetworkBlockedError):
            socket.create_connection(("example.com", 80))
        with pytest.raises(offline.NetworkBlockedError):
            socket.gethostbyname("example.com")
        blocked = len(network_attempts)

        server = serve.make_server(port=0)
        assert server.server_address[0] == "127.0.0.1"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            page = _local_get(port, "/")
            state = _local_get(port, "/api/state")
            wrong_host = _local_get(port, "/", host="attacker.example")
        finally:
            server.shutdown()
            server.server_close()
    assert len(network_attempts) == blocked  # serving made no blocked attempt
    assert page.startswith(b"HTTP/1.0 200") and b"<title>Cardinal</title>" in page
    # The page loads nothing from elsewhere: no external URLs at all.
    body = page.split(b"\r\n\r\n", 1)[1]
    assert b"http://" not in body and b"https://" not in body and b"//cdn" not in body
    assert state.startswith(b"HTTP/1.0 200") and b'"cards": []' in state
    assert wrong_host.startswith(b"HTTP/1.0 403")


def test_cli_uses_loopback_mode_for_serve_only():
    assert cli.LOOPBACK_LISTENER == {"serve"}
    assert cli.NETWORK_ALLOWED == {"setup"}
