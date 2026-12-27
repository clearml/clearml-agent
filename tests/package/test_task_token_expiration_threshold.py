"""The config the agent writes for a task that runs on a token sets the SDK's token renewal window."""
import json
import time

import pytest

from clearml_agent._vendor import jwt
from clearml_agent.backend_api.session.token_manager import TokenManager
from clearml_agent.commands.worker import Worker
from clearml_agent.external.pyhocon import ConfigFactory

DAY = 24 * 60 * 60


def _token(lifetime_sec):
    now = int(time.time())
    return jwt.encode({"iat": now, "exp": now + lifetime_sec}, "secret", algorithm="HS256")


class _Session(object):
    get_decoded_token = staticmethod(TokenManager.get_decoded_token)

    def __init__(self, config, token, access_key=None, secret_key=None):
        self.config = ConfigFactory.from_dict(config)
        self.token = token
        self.access_key = access_key
        self.secret_key = secret_key


def _dump(tmp_path, session, clean_api_credentials=False):
    worker = Worker.__new__(Worker)
    worker._session = session
    path = tmp_path / "task.conf"
    assert worker.dump_config(str(path), clean_api_credentials=clean_api_credentials)
    return json.loads(path.read_text())


def _config(**auth):
    return {"api": {"credentials": {"access_key": "key", "secret_key": "secret"}, "auth": auth}}


def test_token_only_agent_gives_the_task_a_threshold_of_90_percent_of_the_token_lifetime(tmp_path):
    dumped = _dump(tmp_path, _Session({"api": {"api_server": "http://server"}}, _token(30 * DAY)))
    assert dumped["api"]["auth"]["token_expiration_threshold_sec"] == 27 * DAY


def test_owner_token_task_gets_the_threshold_and_no_credentials(tmp_path):
    session = _Session(_config(token_expiration_threshold_sec=43200), _token(30 * DAY), "key", "secret")
    dumped = _dump(tmp_path, session, clean_api_credentials=True)
    assert dumped["api"]["auth"]["token_expiration_threshold_sec"] == 27 * DAY
    assert "credentials" not in dumped["api"]


def test_task_with_credentials_keeps_the_configured_threshold(tmp_path):
    session = _Session(_config(token_expiration_threshold_sec=43200), _token(30 * DAY), "key", "secret")
    dumped = _dump(tmp_path, session)
    assert dumped["api"]["auth"]["token_expiration_threshold_sec"] == 43200
    assert dumped["api"]["credentials"]["access_key"] == "key"


@pytest.mark.parametrize("configured", [27 * DAY, 29 * DAY])
def test_a_larger_or_equal_configured_threshold_is_kept(tmp_path, configured):
    session = _Session(_config(token_expiration_threshold_sec=configured), _token(30 * DAY), "key", "secret")
    dumped = _dump(tmp_path, session, clean_api_credentials=True)
    assert dumped["api"]["auth"]["token_expiration_threshold_sec"] == configured


def test_a_token_without_lifetime_claims_leaves_the_config_as_is(tmp_path):
    token = jwt.encode({"identity": {}}, "secret", algorithm="HS256")
    dumped = _dump(tmp_path, _Session({"api": {"api_server": "http://server"}}, token))
    assert "auth" not in dumped["api"]


def test_a_quoted_configured_threshold_is_compared_as_a_number(tmp_path):
    session = _Session(_config(token_expiration_threshold_sec="43200"), _token(30 * DAY), "key", "secret")
    dumped = _dump(tmp_path, session, clean_api_credentials=True)
    assert dumped["api"]["auth"]["token_expiration_threshold_sec"] == 27 * DAY


@pytest.mark.parametrize("key", ["request_token_expiration_sec", "req_token_expiration_sec"])
def test_a_shorter_requested_lifetime_caps_the_threshold(tmp_path, key):
    session = _Session(_config(**{key: DAY}), _token(30 * DAY), "key", "secret")
    dumped = _dump(tmp_path, session, clean_api_credentials=True)
    assert dumped["api"]["auth"]["token_expiration_threshold_sec"] == int(DAY * 0.9)
