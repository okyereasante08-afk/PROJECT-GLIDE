"""Caption banner placement and plain-language network errors (developed for this project)."""
import socket

from handsfree.jarvis.agent import NO_INTERNET, SLOW_INTERNET, describe_error
from handsfree.ui_layout import banner_position

SCREEN = (1920, 1080)
SIZE = (800, 150)


def test_banner_top_left_by_default_and_for_messages():
    assert banner_position(SIZE, SCREEN) == (20, 20)
    assert banner_position(SIZE, SCREEN, avoid=(960, 1050)) == (20, 20)   # taskbar target


def test_banner_moves_right_when_target_is_under_it():
    x, y = banner_position(SIZE, SCREEN, avoid=(100, 60))        # e.g. a browser tab
    assert (x, y) == (1920 - 800 - 20, 20)


def test_banner_goes_middle_left_when_both_top_spots_are_taken():
    wide = (1000, 150)                       # wider than half the screen: spots overlap
    assert banner_position(wide, SCREEN, avoid=(960, 60)) == (20, (1080 - 150) // 2)


class APIConnectionError(Exception):
    """Same name as the anthropic SDK's error (matched by name)."""


class APITimeoutError(APIConnectionError):
    pass


def test_dns_failure_means_no_internet():
    try:
        try:
            raise socket.gaierror(11001, "getaddrinfo failed")
        except socket.gaierror as inner:
            raise APIConnectionError("Connection to api.anthropic.com failed") from inner
    except APIConnectionError as e:
        assert describe_error(e) == NO_INTERNET


def test_timeout_is_reported_as_slow():
    assert describe_error(APITimeoutError("Request timed out")) == SLOW_INTERNET


def test_other_errors_keep_their_details():
    assert describe_error(ValueError("bad reply")) == "ValueError: bad reply"
    assert describe_error(RuntimeError("Ollama is not running (start the Ollama app)")) \
        == "RuntimeError: Ollama is not running (start the Ollama app)"
