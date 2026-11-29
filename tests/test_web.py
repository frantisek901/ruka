"""Tests for the hand editor's server.

The important behaviour is not the page -- that is HTML and a human decides
whether it looks right -- but that the editor never destroys the specification
file.  A slider that writes a broken YAML over the only copy of a hand would be
the worst possible failure, so most of these tests are about that.
"""

from __future__ import annotations

import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from ruka.geometry import load
from ruka.web.server import _read_spec_dict, _write_spec_dict, make_app, serve

HANDS = Path(__file__).resolve().parents[1] / "hands"


@pytest.fixture()
def hand_file(tmp_path):
    path = tmp_path / "test_hand.yaml"
    shutil.copy(HANDS / "abstract_v1.yaml", path)
    return path


@pytest.fixture()
def server(hand_file):
    srv, port = serve(hand_file)
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()
    srv.server_close()


def _get(url: str) -> bytes:
    return urllib.request.urlopen(url, timeout=10).read()


def _post(url: str, payload) -> bytes:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=30).read()


def test_page_loads_and_mentions_the_hand(server):
    page = _get(server + "/").decode()
    assert "Editor ruky" in page
    assert "abstract_v1" in page


def test_spec_endpoint_returns_the_yaml(server, hand_file):
    data = json.loads(_get(server + "/spec"))
    on_disk = yaml.safe_load(hand_file.read_text(encoding="utf-8"))
    assert data["name"] == on_disk["name"]
    assert data["domain"] == on_disk["domain"]
    assert len(data["anatomy"]["fingers"]) == len(on_disk["anatomy"]["fingers"])


def test_preview_returns_a_png(server):
    spec = json.loads(_get(server + "/spec"))
    png = _post(server + "/preview", spec)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 1000


def test_preview_rejects_a_broken_spec_without_writing(server, hand_file):
    spec = json.loads(_get(server + "/spec"))
    spec["domain"]["resolution"] = 500
    before = hand_file.read_text(encoding="utf-8")
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(server + "/preview", spec)
    assert exc.value.code == 422
    assert hand_file.read_text(encoding="utf-8") == before


def test_save_writes_the_change(server, hand_file):
    spec = json.loads(_get(server + "/spec"))
    spec["orientation"]["tilt_deg"] = 25
    _post(server + "/save", spec)
    assert load(hand_file).orientation.tilt_deg == 25.0


def test_save_of_an_invalid_spec_leaves_the_file_alone(server, hand_file):
    """The file on disk is the only copy.  A failed save must not touch it."""
    spec = json.loads(_get(server + "/spec"))
    spec["orientation"]["tilt_deg"] = 33
    _post(server + "/save", spec)
    good_contents = hand_file.read_text(encoding="utf-8")

    broken = json.loads(_get(server + "/spec"))
    broken["domain"]["resolution"] = 500
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(server + "/save", broken)
    assert exc.value.code == 422
    assert hand_file.read_text(encoding="utf-8") == good_contents
    assert load(hand_file).orientation.tilt_deg == 33.0


def test_save_of_malformed_json_is_rejected(server):
    req = urllib.request.Request(server + "/save", data=b"{not json",
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == 400


def test_no_temporary_files_are_left_behind(server, hand_file):
    spec = json.loads(_get(server + "/spec"))
    _post(server + "/preview", spec)
    _post(server + "/save", spec)
    leftovers = [p.name for p in hand_file.parent.iterdir() if "preview" in p.name
                 or "saving" in p.name]
    assert leftovers == []


def test_unknown_route_is_404(server):
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(server + "/nope")
    assert exc.value.code == 404


def test_write_then_read_roundtrip(hand_file):
    data = _read_spec_dict(hand_file)
    data["orientation"]["roll_deg"] = -7
    _write_spec_dict(hand_file, data)
    again = _read_spec_dict(hand_file)
    assert again["orientation"]["roll_deg"] == -7
    # the file still loads as a hand, comments or no comments
    assert load(hand_file).orientation.roll_deg == -7


def test_saved_file_says_that_comments_were_lost(hand_file):
    data = _read_spec_dict(hand_file)
    _write_spec_dict(hand_file, data)
    text = hand_file.read_text(encoding="utf-8")
    assert "komentáře" in text.lower()
