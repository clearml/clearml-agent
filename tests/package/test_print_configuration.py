"""
The configuration printout (sent to every task's console log) hides credentials
"""
import logging
from pathlib import Path
from types import SimpleNamespace

import clearml_agent
from clearml_agent.external.pyhocon import ConfigFactory
from clearml_agent.session import Session


def _print_configuration(conf, capsys):
    shipped_agent_conf = ConfigFactory.parse_file(
        str(Path(clearml_agent.__file__).parent / "backend_api/config/default/agent.conf")
    )
    agent = dict(shipped_agent_conf.as_plain_ordered_dict(), **conf.get("agent", {}))
    tree = ConfigFactory.from_dict(dict(conf, agent=agent))
    session = SimpleNamespace(
        config=SimpleNamespace(get=tree.get, to_dict=tree.as_plain_ordered_dict),
        log=logging.getLogger(__name__),
        version="test",
        _config_file="test",
    )
    Session.print_configuration(session)
    return capsys.readouterr().out


def test_print_configuration_hides_credentials(capsys):
    out = _print_configuration({
        "api": {"credentials": {"access_key": "CLEARMLACCESS", "secret_key": "CLEARMLSECRET"}},
        "sdk": {"aws": {"s3": {"key": "AKIAS3KEY", "credentials": [{"bucket": "my-bucket", "key": "AKIACREDKEY"}]}}},
        "auto_scaler": {"v1": {"aws": {
            "aws_access_key_id": "AKIAAUTOSCALER",
            "extra_vm_bash_script": "echo some-unrecognizable-secret > /root/.registry",
        }}},
        "agent": {
            "extra_docker_shell_script": ["huggingface-cli login --token hf_x", "apt-get update"],
            "CUSTOM": {"AWS_SECRET_ACCESS_KEY": "UPPERCASESECRET"},
        },
    }, capsys)
    for leaked in ("CLEARMLACCESS", "CLEARMLSECRET", "AKIAS3KEY", "AKIACREDKEY", "AKIAAUTOSCALER",
                   "some-unrecognizable-secret", "hf_x", "UPPERCASESECRET"):
        assert leaked not in out
    assert "apt-get update" in out
    assert "my-bucket" in out
