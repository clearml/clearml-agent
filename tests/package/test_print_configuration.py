"""
The configuration printout (sent to every task's console log) hides credentials
"""
import copy
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import clearml_agent
from clearml_agent.external.pyhocon import ConfigFactory, ConfigTree
from clearml_agent.helper.docker_args import configure_secret_masking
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


@pytest.fixture
def default_masking(monkeypatch):
    for name in ("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS", "CLEARML_AGENT_HIDE_ALL_VALUES"):
        monkeypatch.delenv(name, raising=False)
    configure_secret_masking()
    yield
    configure_secret_masking()


def test_print_configuration_extra_patterns_and_hide_all(capsys, default_masking):
    conf = {"agent": {
        "enable_git_ask_pass": True,
        "custom_section": {"sentry_dsn": "https://k@sentry.io/1", "region": "eu-west-1"},
    }}

    out = _print_configuration(conf=conf, capsys=capsys)
    assert "sentry.io" in out and "eu-west-1" in out

    configure_secret_masking(extra_patterns=["dsn"])
    out = _print_configuration(conf=conf, capsys=capsys)
    assert "sentry.io" not in out and "eu-west-1" in out

    # an invalid pattern masks every value
    configure_secret_masking(extra_patterns=["dsn", "a)|(?:b"])
    out = _print_configuration(conf=conf, capsys=capsys)
    assert "sentry.io" not in out and "eu-west-1" not in out

    configure_secret_masking(hide_all=True)
    out = _print_configuration(conf=conf, capsys=capsys)
    assert "sentry.io" not in out and "eu-west-1" not in out
    assert "agent.custom_section.region = ****" in out
    # dont_hide_secrets still applies
    assert "agent.enable_git_ask_pass = true" in out


def test_print_configuration_hide_all_without_sanitize_lists(capsys, default_masking):
    configure_secret_masking(hide_all=True)
    conf = {"agent": {
        "sanitize_config_printout": {
            "hide_secrets": [], "hide_secrets_recursive": [], "docker_commands": [], "urls": [],
        },
        "custom_section": {"region": "eu-west-1"},
    }}
    out = _print_configuration(conf=conf, capsys=capsys)
    assert "eu-west-1" not in out
    assert "agent.custom_section.region = ****" in out


def test_print_configuration_shows_the_extra_patterns(capsys, default_masking):
    configure_secret_masking(extra_patterns=["dsn", "customer_id"], hide_all=True)
    patterns = {"hide_secrets_extra_patterns": ["dsn", "customer_id"]}
    # the shipped agent.conf, then a sanitize_config_printout section without dont_hide_secrets (the built-in default)
    for agent in (patterns, dict(patterns, sanitize_config_printout={"hide_secrets": ["secret"]})):
        out = _print_configuration(conf={"agent": agent}, capsys=capsys)
        assert "agent.hide_secrets_extra_patterns.0 = dsn" in out
        assert "agent.hide_secrets_extra_patterns.1 = customer_id" in out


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


def test_print_configuration_hide_all_hides_docker_scripts_when_they_are_shown(capsys, default_masking):
    configure_secret_masking(hide_all=True)
    # a dont_hide_secrets pattern shows a key under hide_all_values, but not the docker scripts
    printout = {"dont_hide_secrets": ["^enable_git_ask_pass$", "_script$"]}
    out = _print_configuration(
        {"agent": dict(SCRIPTS, hide_docker_scripts=False, sanitize_config_printout=printout)}, capsys)
    for key in SCRIPTS:
        assert "agent.{} = ****\n".format(key) in out
    for text in ("LEAKMARK", "apt-get", "echo"):
        assert text not in out


def test_print_configuration_shows_the_patterns_in_effect(capsys, default_masking):
    # the configuration's list is the vault's, which replaced the file's; the patterns in effect add them up
    configure_secret_masking(extra_patterns=["dsn", "tenant"])
    out = _print_configuration({"agent": {"hide_secrets_extra_patterns": ["tenant"]}}, capsys)
    assert "agent.hide_secrets_extra_patterns.0 = dsn" in out and "agent.hide_secrets_extra_patterns.1 = tenant" in out


def test_print_configuration_matches_extra_patterns_as_the_printed_text(capsys, default_masking):
    # dots and dashes in a key match "_" in a pattern, as in a script or the docker command
    configure_secret_masking(extra_patterns=["customer_id", "sentry_dsn"])
    # a quoted key with a dot ("sentry.dsn": x)
    out = _print_configuration({"sdk": {"custom": {
        "customer-id": "CUSTMARKdashed", '"sentry.dsn"': "DSNMARKdotted", "region": "eu-west-1"}}}, capsys)
    assert "MARK" not in out and "sdk.custom.region = eu-west-1" in out


@pytest.mark.parametrize("pattern", [".+", "en"])
def test_print_configuration_shows_the_keys_of_a_section_an_extra_pattern_names(pattern, capsys, default_masking):
    configure_secret_masking(extra_patterns=[pattern])
    out = _print_configuration({"agent": {
        "hide_secrets_extra_patterns": [pattern], "custom_section": {"region": "REGIONMARK"}}}, capsys)
    # the agent section's values are masked, the patterns in effect are shown
    assert "agent = ****" not in out and "REGIONMARK" not in out
    assert "agent.custom_section.region = ****" in out
    assert "agent.hide_secrets_extra_patterns.0 = {}".format(pattern) in out
