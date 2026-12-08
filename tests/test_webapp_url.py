"""Link handling for the workbench's yt-dlp input."""

from __future__ import annotations


import pytest


from webapp.server import _validate_url


@pytest.mark.parametrize(
    "value",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://example.com/song.mp3",
        "http://example.com/audio",
    ],
)
def test_public_http_links_are_accepted(value: str) -> None:
    assert _validate_url(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "not a url",
        "file:///etc/passwd",
        "ftp://example.com/song.mp3",
        "http://localhost:8000/song.wav",
        "http://127.0.0.1/song.wav",
        "http://10.0.0.5/song.wav",
        "http://192.168.1.20/song.wav",
        "http://100.111.69.56/song.wav",
        "http://[::1]/song.wav",
        "http://printer.local/song.wav",
    ],
)
def test_local_or_unsupported_links_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        _validate_url(value)


def test_host_allowlist_limits_link_downloads(monkeypatch) -> None:
    import webapp.server as server

    monkeypatch.setattr(
        server, "ALLOWED_URL_HOSTS", ("youtube.com", "youtu.be", "bandcamp.com")
    )
    assert server._validate_url(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    ) == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert server._validate_url("https://youtu.be/dQw4w9WgXcQ")
    assert server._validate_url("https://artist.bandcamp.com/track/song")
    with pytest.raises(ValueError):
        server._validate_url("https://example.com/song.mp3")
