import pytest

from translation_gateway import config
from translation_gateway.config import Settings


def test_defaults():
    s = config.load({})
    assert s == Settings()
    assert (s.host, s.port, s.idle_timeout, s.threads, s.device) == ("0.0.0.0", 8000, 600.0, 0, "auto")
    assert (s.queue_size, s.max_batch_tokens, s.max_input_chars) == (4, 1024, 100_000)


def test_environment():
    env = {
        "HOST": "127.0.0.1",
        "PORT": "9000",
        "IDLE_TIMEOUT": "2.5",
        "THREADS": "2",
        "DEVICE": "cpu",
        "QUEUE_SIZE": "0",
        "MAX_BATCH_TOKENS": " 512 ",
        "MAX_INPUT_CHARS": "5",  # not a deployment setting
    }
    s = config.load(env)
    assert (s.host, s.port, s.idle_timeout, s.threads, s.device) == ("127.0.0.1", 9000, 2.5, 2, "cpu")
    assert (s.queue_size, s.max_batch_tokens, s.max_input_chars) == (0, 512, 100_000)


def test_empty_values_keep_the_defaults():
    assert config.load({"PORT": "", "DEVICE": "  "}) == Settings()


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"PORT": "http"}, "PORT must be an integer"),
        ({"IDLE_TIMEOUT": "ten"}, "IDLE_TIMEOUT must be a number"),
        ({"PORT": "70000"}, "PORT must be 1 to 65535"),
        ({"DEVICE": "gpu"}, "DEVICE must be one of auto, cpu, cuda"),
        ({"IDLE_TIMEOUT": "-1"}, "IDLE_TIMEOUT must be 0 or more"),
        ({"THREADS": "-2"}, "THREADS must be 0 or more"),
        ({"QUEUE_SIZE": "-1"}, "QUEUE_SIZE must be 0 or more"),
        ({"MAX_BATCH_TOKENS": "100"}, "MAX_BATCH_TOKENS must be at least 200"),
    ],
)
def test_invalid_values(env, message):
    with pytest.raises(ValueError, match=message):
        config.load(env)
