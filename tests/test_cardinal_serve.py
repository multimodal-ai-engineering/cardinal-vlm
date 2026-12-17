"""`cardinal serve`: card export, chapter-title edits and request checks.

The loopback-only guard is tested in test_cardinal_offline.py. Here the server runs
without the guard so the test can use http.client.
"""

import http.client
import json
import threading

import pytest
from test_cardinal_cards import index_home  # noqa: F401
from test_cardinal_film import film_home, small_film  # noqa: F401

from cardinal import documentary, make_cards, serve


@pytest.fixture
def running(film_home):  # noqa: F811
    make_cards.run_cards()
    documentary.run_film("documentary")
    server = serve.make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield film_home, server.server_port
    server.shutdown()
    server.server_close()


def request(port, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    data = json.dumps(body).encode() if body is not None else None
    connection.request(method, path, body=data, headers=headers or {})
    response = connection.getresponse()
    return response.status, response.read()


JSON = {"Content-Type": "application/json"}


def test_state_lists_cards_and_chapters(running):
    _, port = running
    status, body = request(port, "GET", "/api/state")
    data = json.loads(body)
    assert status == 200
    assert data["cards"][0]["id"] == "year_in_numbers"
    assert len(data["film"]["chapters"]) == 3 and data["film"]["file"] in data["films"]
    status, png = request(port, "GET", "/cards/" + data["cards"][0]["file"])
    assert status == 200 and png.startswith(b"\x89PNG")
    status, part = request(port, "GET", "/film/" + data["film"]["file"],
                           headers={"Range": "bytes=0-99"})
    assert status == 206 and len(part) == 100


def test_files_only_by_listed_name(running):
    _, port = running
    assert request(port, "GET", "/cards/../index/2026.lance")[0] == 404
    assert request(port, "GET", "/film/%2e%2e%2fchapters.json")[0] == 404


def test_export_and_titles(running):
    home, port = running
    cards = json.loads(request(port, "GET", "/api/state")[1])["cards"]
    chosen = [cards[0]["file"], cards[2]["file"]]
    status, body = request(port, "POST", "/api/export", {"cards": chosen}, JSON)
    assert status == 200 and json.loads(body)["exported"] == 2
    assert sorted(p.name for p in (home / "out" / "export").iterdir()) == sorted(chosen)
    state = json.loads(request(port, "GET", "/api/state")[1])
    assert [c["selected"] for c in state["cards"]][:3] == [True, False, True]

    status, _ = request(port, "POST", "/api/chapters", {"titles": {"2": "The long summer"}}, JSON)
    assert status == 200
    state = json.loads(request(port, "GET", "/api/state")[1])
    assert state["film"]["chapters"][1]["title"] == "The long summer"
    # The next render uses the edited title.
    result = documentary.run_film("documentary")
    assert result["chapters"][1]["title"] == "The long summer"


def test_posts_need_json_from_this_page(running):
    _, port = running
    form = {"Content-Type": "application/x-www-form-urlencoded"}
    assert request(port, "POST", "/api/render", {}, form)[0] == 403
    other = {**JSON, "Origin": "http://attacker.example"}
    assert request(port, "POST", "/api/render", {}, other)[0] == 403
    wrong_host = {**JSON, "Host": "attacker.example"}
    assert request(port, "POST", "/api/render", {}, wrong_host)[0] == 403


def test_rerender_in_background(running):
    import time

    _, port = running
    status, body = request(port, "POST", "/api/render", {}, JSON)
    assert status == 200 and json.loads(body)["ok"]
    for _ in range(120):
        state = json.loads(request(port, "GET", "/api/state")[1])["render"]
        if state["state"] != "running":
            break
        time.sleep(0.5)
    assert state == {"state": "done", "message": "Done"}
