"""
The configuration printout (sent to every task's console log) hides credentials
"""
import copy
import logging
from pathlib import Path
from types import SimpleNamespace

import clearml_agent
from clearml_agent.external.pyhocon import ConfigFactory, ConfigTree
from clearml_agent.session import Session


def _print_configuration(conf, capsys, vault=None):
    shipped_agent_conf = ConfigFactory.parse_file(
        str(Path(clearml_agent.__file__).parent / "backend_api/config/default/agent.conf")
    )
    agent = dict(shipped_agent_conf.as_plain_ordered_dict(), **conf.get("agent", {}))
    tree = ConfigFactory.from_dict(dict(conf, agent=agent))
    pre_vault_config = None
    if vault:
        # as Session.load_vaults merges the vaults of the session's user
        pre_vault_config, tree = tree, ConfigTree.merge_configs(
            copy.deepcopy(tree), ConfigFactory.from_dict(vault), copy_trees=True)
    session = SimpleNamespace(
        config=SimpleNamespace(get=tree.get, to_dict=tree.as_plain_ordered_dict), pre_vault_config=pre_vault_config,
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
    assert "agent.extra_docker_shell_script = ****\n" in out
    assert "my-bucket" in out


SCRIPTS = {
    "extra_docker_shell_script": [
        "echo 'aws_secret_access_key = LEAKMARKextra' >> ~/.aws/credentials", "apt-get update"],
    "docker_init_bash_script": ["echo 'password = \"LEAKMARKinit\"' >> auth.toml", "apt-get install -y git"],
    "docker_preprocess_bash_script": ["echo LEAKMARKpre | docker login -u me --password-stdin", "echo starting"],
}


def test_print_configuration_hides_docker_scripts(capsys):
    out = _print_configuration({"agent": dict(SCRIPTS)}, capsys)
    for key in SCRIPTS:
        assert "agent.{} = ****\n".format(key) in out
    for text in ("LEAKMARK", "apt-get", "echo"):
        assert text not in out


def test_print_configuration_masks_docker_scripts_when_not_hidden(capsys):
    out = _print_configuration({"agent": dict(SCRIPTS, hide_docker_scripts=False)}, capsys)
    for shown in ("agent.extra_docker_shell_script.1 = apt-get update", "aws_secret_access_key \\= ********",
                  "password \\= ********", "agent.docker_preprocess_bash_script.0 = echo ******** | docker login"):
        assert shown in out, shown
    assert "LEAKMARK" not in out


def test_print_configuration_hides_docker_scripts_whatever_the_vaults_say(capsys):
    # the agent that runs a task in its container with the owner's token loads the owner's vaults
    out = _print_configuration({"agent": dict(SCRIPTS)}, capsys, vault={"agent": {"hide_docker_scripts": False}})
    assert "agent.extra_docker_shell_script = ****\n" in out
    assert "LEAKMARK" not in out
