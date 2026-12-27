"""
Extra secret-name patterns and the "hide all values" switch
"""
import logging
import os
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from clearml_agent.backend_api.config import load
from clearml_agent.commands import worker
from clearml_agent.commands.worker import Worker, set_task_container
from clearml_agent.definitions import ENV_DOCKER_HOST_MOUNT
from clearml_agent.external.pyhocon import ConfigFactory
from clearml_agent.helper.docker_args import (
    _ANY_CONFIG_SET_RE,
    DockerArgsSanitizer,
    configure_secret_masking,
    is_extra_secret_name,
    is_secret_name,
    sanitize_secrets_in_text,
    secret_masking_env,
    secret_masking_settings,
)
from clearml_agent.session import Session

ENV_VARS = ("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS", "CLEARML_AGENT_HIDE_ALL_VALUES")


def _use_config_file(monkeypatch, conf):
    # Session(config_file=...) exports both variables, monkeypatch restores them after the test
    monkeypatch.setenv("CLEARML_CONFIG_FILE", str(conf))
    monkeypatch.setenv("TRAINS_CONFIG_FILE", str(conf))


@pytest.fixture(autouse=True)
def default_masking(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    configure_secret_masking()
    yield
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    configure_secret_masking()


class _Session:
    # the agent's session without vaults
    pre_vault_config = None

    class config:
        @staticmethod
        def get(key, default=None):
            return True if key == "agent.hide_docker_command_env_vars.enabled" else default


class _DisabledSession:
    pre_vault_config = None

    class config:
        @staticmethod
        def get(key, default=None):
            return False if key == "agent.hide_docker_command_env_vars.enabled" else default


def _saved_containers(docker_arguments, docker_bash_script="", dont_hide_keys=()):
    # the containers set_task_container saves on the task
    edits = []
    session = SimpleNamespace(
        config=ConfigFactory.from_dict({}), pre_vault_config=None, check_min_api_version=lambda version: True,
        send_request=lambda **kwargs: edits.append(kwargs["json"]["container"]) or SimpleNamespace(ok=True),
    )
    set_task_container(
        session=session, task_id="task-id", docker_image="img", docker_arguments=docker_arguments,
        docker_bash_script=docker_bash_script, dont_hide_keys=dont_hide_keys,
    )
    return edits


TEXT = "export SENTRY_DSN=https://k@sentry.io/1 MODE=fast DB_PASSWORD=p --dsn abc X-Dsn: hdr"
CMD = ["docker", "run", "-e", "SENTRY_DSN=dsnvalue", "--env=MODE=fast", "-e", "HF_TOKEN=hf_x", "-eFOO=bar",
       "-v", "/data:/data", "--network=host", "img"]


def test_defaults_unchanged():
    assert sanitize_secrets_in_text(TEXT) == (
        "export SENTRY_DSN=https://********@sentry.io/1 MODE=fast DB_PASSWORD=******** --dsn abc X-Dsn: hdr"
    )
    assert not is_secret_name(name="SENTRY_DSN")


def test_extra_patterns_in_text_and_docker_command():
    configure_secret_masking(extra_patterns=["dsn"])
    assert sanitize_secrets_in_text(TEXT) == (
        "export SENTRY_DSN=******** MODE=fast DB_PASSWORD=******** --dsn ******** X-Dsn: ********"
    )
    assert DockerArgsSanitizer.sanitize_docker_command(session=_Session, docker_command=CMD) == [
        "docker", "run", "-e", "SENTRY_DSN=********", "--env=MODE=fast", "-e", "HF_TOKEN=********", "-eFOO=bar",
        "-v", "/data:/data", "--network=host", "img",
    ]


@pytest.mark.parametrize("pattern", ["client.*id", ".+", "nt.i", "^client_id$"])
def test_broad_extra_pattern_does_not_weaken_built_in_masking(pattern):
    configure_secret_masking(extra_patterns=[pattern])
    masked = sanitize_secrets_in_text("CLIENT_ID=1 DB_PASSWORD=hunter2 DEPLOY_ID=2 --token tok123")
    assert "hunter2" not in masked and "tok123" not in masked
    assert masked.startswith("CLIENT_ID=********")


def test_extra_patterns_are_searched_in_the_name_only():
    configure_secret_masking(extra_patterns=["^dsn$"])
    assert sanitize_secrets_in_text("DSN=a SENTRY_DSN=b") == "DSN=******** SENTRY_DSN=b"
    assert is_secret_name(name="dsn") and not is_secret_name(name="SENTRY_DSN")


def test_extra_patterns_from_env_are_added_to_config(monkeypatch):
    monkeypatch.setenv("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS", "customer_id  tenant")
    configure_secret_masking(extra_patterns=["dsn"])
    assert is_secret_name(name="SENTRY_DSN") and is_secret_name(name="MY_CUSTOMER_ID") and is_secret_name(name="TENANT")
    assert not is_secret_name(name="MODE")


def test_invalid_extra_patterns_turn_hide_all_on(capsys):
    too_large, too_deep = "a{4294967296}", "(" * 2000 + ")" * 2000
    for bad in ("[unclosed", "a|", "x*", too_large, too_deep):
        configure_secret_masking(extra_patterns=["dsn", "(group)", bad])
        assert "ignoring secret masking pattern {!r}".format(bad) in capsys.readouterr().out
        patterns, hide_all = secret_masking_settings()
        assert [p.pattern for p in patterns] == ["dsn", "(group)"] and hide_all is True
        assert sanitize_secrets_in_text(s="MODE=fast") == "MODE=********"
    configure_secret_masking(extra_patterns=["[unclosed"])
    assert capsys.readouterr().out == "", "a warning is printed once"
    configure_secret_masking(extra_patterns=["dsn", "(group)"])
    assert secret_masking_settings()[1] is False


def test_invalid_extra_pattern_from_env_turns_hide_all_on_for_the_task_agent(monkeypatch, capsys):
    monkeypatch.setenv("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS", "(unclosed dsn")
    configure_secret_masking()
    assert "ignoring secret masking pattern '(unclosed'" in capsys.readouterr().out
    assert secret_masking_env() == {
        "CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS": "dsn", "CLEARML_AGENT_HIDE_ALL_VALUES": "1",
    }


def test_is_secret_name_accepts_names_that_are_not_strings():
    assert not is_secret_name(name=1234) and not is_secret_name(name=None)
    configure_secret_masking(extra_patterns=["^12"])
    assert is_secret_name(name=1234)
    configure_secret_masking(hide_all=True)
    assert is_secret_name(name=1234) and is_secret_name(name=None)


def test_extra_patterns_as_a_string():
    configure_secret_masking(extra_patterns="dsn customer")
    assert is_secret_name(name="SENTRY_DSN") and is_secret_name(name="CUSTOMER_ID")
    assert not is_secret_name(name="MODE")


def test_hide_all_text_masks_every_assignment_and_option_value():
    configure_secret_masking(hide_all=True)
    assert sanitize_secrets_in_text(
        "python t.py lr=0.1 MODE=fast --shm-size=8g --network=host -eFOO=bar pip install torch==2.1.0"
    ) == (
        "python t.py lr=******** MODE=******** --shm-size=******** --network=******** -eFOO=******** pip install "
        "torch==2.1.0"
    )
    # an option's value after a space is not known to be one: it can be the image or a positional argument
    assert sanitize_secrets_in_text("docker run --rm img train.py --region eu") == (
        "docker run --rm img train.py --region eu")
    assert sanitize_secrets_in_text("""export ARGS='--region=eu' ; run "--bucket=b" --opts="a b" --env=MODE=x""") == (
        'export ARGS=******** ; run "--bucket=********" --opts=******** --env=MODE=********')
    # a header without a space after the colon where it starts a quoted string, not an image tag
    assert sanitize_secrets_in_text("curl -H 'X-Customer:acme' u ; docker pull my-image:1.0") == (
        "curl -H 'X-Customer:********' u ; docker pull my-image:1.0")
    assert sanitize_secrets_in_text("-v=/a:/b -p=8080:80 -e=K=v") == "-v=/a:/b -p=8080:80 -e=K=********"
    assert sanitize_secrets_in_text("-eHF_TOKEN=abc my-API_KEY=def") == "-eHF_TOKEN=******** my-API_KEY=********"
    assert sanitize_secrets_in_text(
        "--label owner-email=a@b.c java -Ddb.url=u -Pregion=r docker run -teMODE=m img JAVA_OPTS+=x --from-literal=k=v"
    ) == (
        "--label owner-email=******** java -Ddb.url=******** -Pregion=******** docker run -teMODE=******** img "
        "JAVA_OPTS+=******** --from-literal=k=********"
    )
    assert sanitize_secrets_in_text("lr=0.1", hide_all=False) == "lr=0.1"


def test_hide_all_docker_command_masks_every_env_value():
    configure_secret_masking(hide_all=True)
    assert DockerArgsSanitizer.sanitize_docker_command(session=_DisabledSession, docker_command=CMD) == [
        "docker", "run", "-e", "SENTRY_DSN=********", "--env=MODE=********", "-e", "HF_TOKEN=********",
        "-eFOO=********", "-v", "/data:/data", "--network=********", "img",
    ]


@pytest.mark.parametrize("value, expected", [("1", True), ("true", True), ("0", False), ("", False), ("maybe", True)])
def test_hide_all_from_env(monkeypatch, value, expected):
    monkeypatch.setenv("CLEARML_AGENT_HIDE_ALL_VALUES", value)
    configure_secret_masking()
    assert is_secret_name(name="MODE") is expected


@pytest.mark.parametrize("value, expected", [
    (True, True), ("true", True), ("false", False), (0, False), ("maybe", True), (2, True),
])
def test_hide_all_config_values(value, expected):
    configure_secret_masking(hide_all=value)
    assert secret_masking_settings()[1] is expected


@pytest.mark.parametrize("value", [5, True, 1.5])
def test_extra_patterns_of_a_wrong_type_turn_hide_all_on(value, capsys):
    configure_secret_masking(extra_patterns=value)
    assert secret_masking_settings() == ([], True)
    assert "ignoring agent.hide_secrets_extra_patterns" in capsys.readouterr().out
    configure_secret_masking(extra_patterns=[value, "dsn"])
    patterns, hide_all = secret_masking_settings()
    assert [p.pattern for p in patterns] == ["dsn"] and hide_all is True
    assert "ignoring secret masking pattern {!r}: not a string".format(value) in capsys.readouterr().out


@pytest.mark.parametrize("text, expected", [
    ("--env=SENTRY_DSN=abc", "--env=SENTRY_DSN=********"),
    ("JAVA_OPTS=-Dsentry.dsn=abc", "JAVA_OPTS=-Dsentry.dsn=********"),
    ("--cfg=customer_id=12345", "--cfg=customer_id=********"),
    ("helm --set=sentry.dsn=abc", "helm --set=sentry.dsn=********"),
    ("SENTRY_DSN==abc pip install pkg==1.0", "SENTRY_DSN==******** pip install pkg==1.0"),
    ("--customer-id 42 Customer-Id: 42", "--customer-id ******** Customer-Id: ********"),
])
def test_extra_patterns_nested_and_dashed_names(text, expected):
    configure_secret_masking(extra_patterns=["dsn", "customer_id"])
    assert sanitize_secrets_in_text(text) == expected


@pytest.mark.parametrize("pattern, text, expected", [
    # an attached option is not part of the name
    ("^dsn$", "DSN=a -eDSN=b -dteDSN=c -Ddsn=d", "DSN=******** -eDSN=******** -dteDSN=******** -Ddsn=********"),
    ("^email$", "gradle build -Pemail=a", "gradle build -Pemail=********"),
    # the name is the whole dotted or dashed name, its dots and dashes also match "_"
    # a `NAME: VALUE` line runs to its end, as a YAML value
    ("^sentry_dsn$", "java -Dsentry.dsn=a --from-literal=sentry-dsn=b --sentry.dsn=d sentry_dsn: c e",
     "java -Dsentry.dsn=******** --from-literal=sentry-dsn=******** --sentry.dsn=******** sentry_dsn: ********"),
    ("sentry\\.dsn", "JAVA_OPTS=-Dsentry.dsn=a", "JAVA_OPTS=-Dsentry.dsn=********"),
    ("customer_id", "helm --set customer-id=42 CUSTOMER_ID+=7",
     "helm --set customer-id=******** CUSTOMER_ID+=********"),
    ("^dsn$", "-Dsentry.dsn=a SENTRY_DSN=b", "-Dsentry.dsn=a SENTRY_DSN=b"),
])
def test_extra_patterns_match_the_whole_name(pattern, text, expected):
    configure_secret_masking(extra_patterns=[pattern])
    assert sanitize_secrets_in_text(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("echo 'sentry_dsn = SPACEDMARK' > ~/.sentryclirc", "echo 'sentry_dsn = ********' > ~/.sentryclirc"),
    ("SENTRY_DSN\t=\tSPACEDMARK", "SENTRY_DSN\t=\t********"),
    # as in a configuration file, a value after spaces runs to the end of the line or to a quote
    ("sentry_dsn = SPACED MARK;x  \nnext", "sentry_dsn = ********\nnext"),
    # it stops before a command separator, a printf \n, and a name written as $NAME is a variable, not an assignment
    ("sentry_dsn = SPACED MARK ; echo next && x_dsn = b || true",
     "sentry_dsn = ******** ; echo next && x_dsn = ******** || true"),
    ("echo 'sentry_dsn = SPACEDMARK' | tee f", "echo 'sentry_dsn = ********' | tee f"),
    ("printf 'sentry_dsn = SPACED MARK\\nmode = fast'", "printf 'sentry_dsn = ********\\nmode = fast'"),
    ("[ $SENTRY_DSN = skip ] && test $dsn = none", "[ $SENTRY_DSN = skip ] && test $dsn = none"),
    ("sentry:\n  dsn: SPACED MARK # comment\n  mode: fast", "sentry:\n  dsn: ********\n  mode: fast"),
    ("sentry.dsn =SPACEDMARK; customer_id= SPACEDMARK", "sentry.dsn =********"),
    # a value after a bare "=" is one word
    ("echo \"customer_id= SPACED MARK\" ; SENTRY_DSN=SPACED MARK",
     "echo \"customer_id= ********\" ; SENTRY_DSN=******** MARK"),
    # a name after a spaced assignment that is not masked
    ("mode = fast ; sentry_dsn = SPACEDMARK", "mode = fast ; sentry_dsn = ********"),
    ("JAVA_OPTS = -Dsentry.dsn=SPACEDMARK -Xmx1g", "JAVA_OPTS = -Dsentry.dsn=******** -Xmx1g"),
    ("SENTRY_DSN == SPACEDMARK pip install 'pkg == 1.0' pkg==1.0",
     "SENTRY_DSN == ********'pkg == 1.0' pkg==1.0"),
])
def test_extra_patterns_match_spaces_around_the_separator(text, expected):
    configure_secret_masking(extra_patterns=["dsn", "customer_id"])
    assert sanitize_secrets_in_text(text) == expected
    # the printed docker command (the "Executing" line) masks a setup script the same way
    command = ["docker", "run", "img", "bash", "-c", text]
    assert DockerArgsSanitizer.sanitize_docker_command(session=_Session, docker_command=command)[-1] == expected


def test_hide_all_matches_spaces_around_the_separator():
    configure_secret_masking(hide_all=True)
    assert sanitize_secrets_in_text("echo 'region = PLAINMARK' >> ~/.aws/config") == (
        "echo 'region = ********' >> ~/.aws/config")
    # a value after spaces runs to the end of the line or to a quote, a value after a bare "=" is one word
    assert sanitize_secrets_in_text("region\t=\tPLAIN MARK;x\nlr=0.1 mode=fast") == (
        "region\t=\t********\nlr=******** mode=********")
    # a `NAME: VALUE` header or YAML line is masked too, prose included
    assert sanitize_secrets_in_text("region: eu-west-1\ncurl -H 'X-Customer: acme' u\nNote: the region is set") == (
        "region: ********\ncurl -H 'X-Customer: ********' u\nNote: ********")
    # a `$NAME` compares a variable, and a hidden docker script's placeholder stays readable
    for kept in ("pip install 'pkg == 1.0' pkg==1.0", "--shm-size = 8g", "a = ", "[ $a = b ] && echo ok",
                 "<hidden: agent.extra_docker_shell_script> ; echo ok"):
        assert sanitize_secrets_in_text(kept) == kept
    found = set()
    sanitize_secrets_in_text("region = PLAINMARK", found=found)
    assert not found
    command = ["docker", "run", "img", "bash", "-c", "echo 'region = PLAINMARK' >> ~/.aws/config"]
    assert DockerArgsSanitizer.sanitize_docker_command(session=_Session, docker_command=command)[-1] == (
        "echo 'region = ********' >> ~/.aws/config")


NAMED_VALUE_FORMS = [
    ("""echo '{"sentry_dsn": "VALUEMARK", "mode": "fast"}' > c.json""",
     """echo '{"sentry_dsn": "********", "mode": "fast"}' > c.json"""),
    ('echo "{\\"dsn\\": \\"VALUEMARK\\"}" > c.json', 'echo "{\\"dsn\\": \\"********\\"}" > c.json'),
    # JSON in a JSON string
    ('{"config": "{\\"dsn\\": \\"VALUEMARK\\"}"}', '{"config": "{\\"dsn\\": \\"********\\"}"}'),
    ("""python -c "print({'Sentry-Dsn': 'VALUEMARK'})\"""", """python -c "print({'Sentry-Dsn': '********'})\""""),
    ('sentry:\n  dsn: "VALUEMARK"\n', 'sentry:\n  dsn: "********"\n'),
    ("sentry-cli config set dsn VALUEMARK", "sentry-cli config set dsn ********"),
    # the quotes are masked with the value, as for a built-in credential name
    ("aws configure set default.sentry_dsn 'VALUEMARK'", "aws configure set default.sentry_dsn ********"),
    ("aws configure --profile p set sentry_dsn VALUEMARK", "aws configure --profile p set sentry_dsn ********"),
    # a --flag=value in a quoted string, and a header without a space after the colon
    ("export ARGS='--sentry-dsn=VALUEMARK'", "export ARGS='--sentry-dsn=********'"),
    ('run "--dsn=VALUEMARK"', 'run "--dsn=********"'),
    ("curl -H 'X-Sentry-Dsn:VALUEMARK' u", "curl -H 'X-Sentry-Dsn:********' u"),
]


@pytest.mark.parametrize("text, expected", NAMED_VALUE_FORMS)
def test_extra_patterns_mask_named_value_forms(text, expected):
    assert sanitize_secrets_in_text(text) == text
    configure_secret_masking(extra_patterns=["dsn"])
    found = set()
    assert sanitize_secrets_in_text(text, found=found) == expected
    # reported with the name it was given under, which decides whether task output masks it
    assert {value for _, value in found} == {"VALUEMARK"} and all(is_extra_secret_name(name=name) for name, _ in found)
    command = ["docker", "run", "img", "bash", "-c", text]
    assert DockerArgsSanitizer.sanitize_docker_command(session=_Session, docker_command=command)[-1] == expected


@pytest.mark.parametrize("text, expected", [
    ("""echo '{"region": "PLAINMARK", "port": 80}'""", """echo '{"region": "********", "port": 80}'"""),
    ('echo "{\\"region\\": \\"PLAINMARK\\"}"', 'echo "{\\"region\\": \\"********\\"}"'),
    ("{'region': 'PLAINMARK'}", "{'region': '********'}"),
    ('region: "PLAINMARK"', 'region: "********"'),
    ("aws configure set region PLAINMARK", "aws configure set region ********"),
    ("aws configure --profile p set region PLAINMARK", "aws configure --profile p set region ********"),
    ("npm config set registry PLAINMARK", "npm config set registry ********"),
    # an escaped quote inside the value, and JSON in a JSON string, masked whole
    ('{"region": "eu\\"PLAINMARK"}', '{"region": "********"}'),
    ('{"config": "{\\"region\\": \\"PLAINMARK\\"}"}', '{"config": "********"}'),
])
def test_hide_all_masks_every_quoted_field_and_config_set_value(text, expected):
    assert sanitize_secrets_in_text(text) == text
    configure_secret_masking(hide_all=True)
    found = set()
    assert sanitize_secrets_in_text(text, found=found) == expected
    # masked for hide_all only, not a known secret value
    assert not found


def test_extra_patterns_mask_a_quoted_value_with_an_escaped_quote():
    configure_secret_masking(extra_patterns=["dsn"])
    assert sanitize_secrets_in_text("""echo '{"sentry_dsn": "a\\"VALUEMARK"}'""") == (
        """echo '{"sentry_dsn": "********"}'""")


def test_hide_all_finds_the_values_masked_for_their_names_as_without_it():
    # hide_all masks the whole value holding them, the values are still known for masking task output
    texts = [
        "echo 'JAVA_OPTS = -Dsentry.dsn=NESTEDMARK1' >> app.env",
        """echo '{"opts": "-Dsentry.dsn=NESTEDMARK2"}' > app.json""",
        "aws configure set opts -Dsentry.dsn=NESTEDMARK3",
        "export ARGS='--opts=-Dsentry.dsn=NESTEDMARK4'",
    ]
    found = {}
    for hide_all in (False, True):
        configure_secret_masking(extra_patterns=["dsn"], hide_all=hide_all)
        found[hide_all] = set()
        for text in texts:
            sanitize_secrets_in_text(text, found=found[hide_all])
    assert {value for _, value in found[False]} == {"NESTEDMARK1", "NESTEDMARK2", "NESTEDMARK3", "NESTEDMARK4"}
    assert found[True] == found[False]


@pytest.mark.parametrize("setting", [
    {}, {"extra_patterns": ["dsn"]}, {"extra_patterns": [".+"]}, {"hide_all": True},
    {"extra_patterns": [".+"], "hide_all": True},
])
def test_poetry_and_netrc_credentials_stay_masked_with_extra_patterns_and_hide_all(setting):
    configure_secret_masking(**setting)
    text = (
        "poetry config http-basic.corp ci-user POETRYMARK1 ; poetry config pypi-token.pypi POETRYMARK2 ; "
        "echo 'machine git.corp login ci-user password NETRCMARK1' > ~/.netrc ; "
        "printf 'machine pypi.corp\\nlogin ci-user\\npassword NETRCMARK2\\n' >> ~/.netrc"
    )
    found = set()
    out = sanitize_secrets_in_text(text, found=found)
    assert "POETRYMARK" not in out and "NETRCMARK" not in out
    assert "http-basic.corp ci-user ********" in out and "machine git.corp login ci-user password ********" in out
    assert {"POETRYMARK1", "POETRYMARK2", "NETRCMARK1", "NETRCMARK2"} <= {value for _, value in found}


def test_anchored_extra_pattern_blocks_the_default_arguments_write_back():
    configure_secret_masking(extra_patterns=["^dsn$"])
    assert not _saved_containers(docker_arguments=["-eDSN=abc123", "--ipc=host"])
    assert not _saved_containers(docker_arguments="-eDSN=abc123 --ipc=host")


@pytest.mark.parametrize("text", [
    "'--a=" * 40000, '"--a ' * 40000, "'--" * 60000, "--a=--a=" * 25000, "a-a:" * 50000, "'a-b:" * 40000,
    "a-a-a-" * 30000, '"a": "\\"' * 25000, '{"a": "{\\"a\\": \\"' * 12000, "\\'a\\': \\'" * 15000, "<a: " * 50000,
    "--a=b --c=d " * 16000, '"a": "x\\"' * 20000,
], ids=["quoted-flags", "quoted-spaced-flags", "quoted-dashes", "flag-values", "headers", "quoted-headers",
        "dashed-run", "escaped-quote-values", "json-in-json", "escaped-single-quotes", "placeholders", "option-values",
        "unclosed-escaped-values"])
@pytest.mark.parametrize("setting", [{"extra_patterns": [".+"]}, {"hide_all": True}], ids=["broad-pattern", "hide-all"])
def test_any_name_masking_is_linear_on_long_lines(text, setting):
    # 200KB of task-controlled text on one line
    configure_secret_masking(**setting)
    started = time.time()
    sanitize_secrets_in_text(s=text, found=set())
    assert time.time() - started < 2


def test_config_set_of_any_name_is_linear_on_a_line_of_config_words():
    # each config word starts a match whose options could run to the end of the line
    for unit in ("config --a ", "config --a b --c ", " --configure", "\t-config"):
        started = time.time()
        list(_ANY_CONFIG_SET_RE.finditer(unit * (200000 // len(unit))))
        assert time.time() - started < 1, unit


def test_deeply_nested_names_are_masked_without_unbounded_recursion():
    configure_secret_masking(extra_patterns=["dsn"])
    word = "X=" + "a=" * 1000 + "1"
    assert sanitize_secrets_in_text("export " + word) == "export X=" + "a=" * 8 + "********"
    assert DockerArgsSanitizer.sanitize_docker_command(session=_Session, docker_command=["-e", word]) == [
        "-e", "X=" + "a=" * 8 + "********",
    ]
    assert sanitize_secrets_in_text("A=B=C=SENTRY_DSN=x") == "A=B=C=SENTRY_DSN=********"


def test_nested_extra_secret_blocks_the_default_arguments_write_back():
    configure_secret_masking(extra_patterns=["dsn"])
    assert not _saved_containers(docker_arguments=["--ipc=host", "--env=SENTRY_DSN=abc123"])
    assert _saved_containers(docker_arguments=["--ipc=host", "--env=MODE=fast"]) == [
        {"image": "img", "arguments": "--ipc=host --env=MODE=fast", "setup_shell_script": ""},
    ]


def test_hide_all_blocks_the_write_back_of_a_container_with_a_masked_value():
    configure_secret_masking(hide_all=True)
    assert not _saved_containers(docker_arguments=["--ipc=host", "--env=MODE=fast"])
    assert not _saved_containers(docker_arguments=["-e", "TOKENIZERS_PARALLELISM=false"],
                                 dont_hide_keys={"TOKENIZERS_PARALLELISM"})
    assert not _saved_containers(docker_arguments=["-v", "/data:/data"], docker_bash_script="export MODE=fast")
    assert not _saved_containers(docker_arguments=["--ipc=host"])
    assert _saved_containers(docker_arguments=["--ipc", "host", "-v", "/data:/data"]) == [
        {"image": "img", "arguments": "--ipc host -v /data:/data", "setup_shell_script": ""},
    ]


def test_a_container_not_saved_is_reported_with_the_reason(capsys):
    assert not _saved_containers(docker_arguments=["-e", "HF_TOKEN=abc", "--ipc=host"])
    # with both settings off, the message the agent prints without them
    assert capsys.readouterr().out == (
        "INFO: Not saving the container on Task task-id: its arguments or setup script look like they hold "
        "credentials, arguments: ['-e', 'HF_TOKEN=********', '--ipc=host']\n"
    )
    configure_secret_masking(hide_all=True)
    assert not _saved_containers(docker_arguments=["--ipc", "host"], docker_bash_script="export MODE=fast")
    assert capsys.readouterr().out == (
        "INFO: Not saving the container on Task task-id: agent.hide_all_values is on (or an "
        "agent.hide_secrets_extra_patterns pattern is invalid), and the printouts mask values in its setup script\n"
    )


def test_the_task_owner_vault_does_not_replace_the_agent_extra_keys(monkeypatch, tmp_path):
    conf = tmp_path / "clearml.conf"
    conf.write_text('agent { hide_docker_command_env_vars { extra_keys: ["LICENSE_SEAT"] } }\n')
    _use_config_file(monkeypatch=monkeypatch, conf=conf)
    agent_config = load()
    # the agent's own vault: its list replaces the configuration file's
    agent_config.set_overrides({"agent": {"hide_docker_command_env_vars": {"extra_keys": ["LICENSE_SEAT", "SEAT_ID"]}}})
    edits = []

    class TaskSession(object):
        # get_task_session: a copy of the agent's session with a deep copy of its configuration
        pre_vault_config = None

        def __init__(self):
            self.config = deepcopy(agent_config)

        def verify_feature_set(self, feature):
            pass

        def check_min_api_version(self, version):
            return True

        def load_vaults(self):
            # the task owner's vault: its list replaces the agent's
            self.config.set_overrides({
                "agent": {"hide_docker_command_env_vars": {"extra_keys": ["MY_VAR"]}},
                "environment": {"OWNER_VAR": "x"},
            })
            return True

        def send_request(self, **kwargs):
            edits.append(kwargs["json"]["container"])
            return SimpleNamespace(ok=True)

    task_session = TaskSession()
    agent = SimpleNamespace(log=logging.getLogger(__name__))
    assert Worker._load_vault_env_as_docker_args(agent, task_session=task_session) == ["-e", "OWNER_VAR=x"]
    for name in ("LICENSE_SEAT", "SEAT_ID"):
        set_task_container(
            session=task_session, task_id="task-id", docker_image="img", docker_arguments=["-e", name + "=1234"])
    assert not edits


def test_sanitize_helpers_pass_hide_all_through():
    # the whole env value is masked (not only its first word), so the env option loop got hide_all too
    container = dict(arguments=["-e", "MODE=two words", "--ipc", "host"], setup_shell_script="export MODE=fast")
    masked = dict(arguments=["-e", "MODE=********", "--ipc", "host"], setup_shell_script="export MODE=********")
    assert DockerArgsSanitizer.sanitize_container(
        session=_DisabledSession, container=container, hide_all=True) == masked
    configure_secret_masking(hide_all=True)
    assert DockerArgsSanitizer.sanitize_container(session=_DisabledSession, container=container) == masked
    assert DockerArgsSanitizer.sanitize_container(
        session=_DisabledSession, container=container, hide_all=False) == container


@pytest.mark.parametrize("pattern", ["debug", ".+"])
def test_extra_patterns_keep_the_login_password_masked(pattern):
    configure_secret_masking(extra_patterns=[pattern])
    assert "hunter2" not in sanitize_secrets_in_text("docker --debug login -u u -p hunter2")


def test_hide_all_keeps_the_password_stdin_masked():
    configure_secret_masking(hide_all=True)
    for text in (
        "env CMD=echo hunter2 | docker login --password-stdin",
        "X=1 docker login --password-stdin <<< hunter2",
    ):
        assert "hunter2" not in sanitize_secrets_in_text(text)
    assert sanitize_secrets_in_text("X==secret pkg==1.0") == "X==******** pkg==1.0"


def test_session_applies_its_configuration(monkeypatch, tmp_path):
    conf = tmp_path / "clearml.conf"
    conf.write_text('agent { hide_secrets_extra_patterns: "dsn tenant", hide_all_values: "false" }\n')
    _use_config_file(monkeypatch=monkeypatch, conf=conf)
    session = Session(only_load_config=True, config_file=str(conf))
    patterns, hide_all = secret_masking_settings()
    assert [p.pattern for p in patterns] == ["dsn", "tenant"] and hide_all is False

    session.config["agent"]["hide_all_values"] = True
    session.apply_secret_masking_config()
    assert secret_masking_settings()[1] is True

    # a list is not taken for an invalid value, which would mask every value
    conf.write_text('agent { hide_secrets_extra_patterns: ["dsn", "tenant"] }\n')
    Session(only_load_config=True, config_file=str(conf))
    patterns, hide_all = secret_masking_settings()
    assert [p.pattern for p in patterns] == ["dsn", "tenant"] and hide_all is False


def test_settings_in_effect_are_passed_to_the_agent_running_the_task(monkeypatch, capsys):
    assert secret_masking_env() == {}
    monkeypatch.setenv("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS", "tenant")
    configure_secret_masking(extra_patterns=["dsn", "a b"], hide_all="yes")
    assert secret_masking_env() == {
        "CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS": "dsn tenant", "CLEARML_AGENT_HIDE_ALL_VALUES": "1",
    }
    assert "'a b' contains whitespace" in capsys.readouterr().out
    monkeypatch.setenv("CLEARML_AGENT_HIDE_ALL_VALUES", "0")
    configure_secret_masking()
    assert secret_masking_env() == {"CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS": "tenant"}


def test_docker_command_passes_the_settings_to_the_container(monkeypatch):
    for name in ENV_DOCKER_HOST_MOUNT.vars + ("KUBERNETES_SERVICE_HOST", "KUBERNETES_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLEARML_DOCKER_SKIP_GPUS_FLAG", "1")
    configure_secret_masking(extra_patterns=["dsn"], hide_all=True)
    worker = SimpleNamespace(
        debug=lambda *_, **__: None, log=logging.getLogger(__name__), _use_podman=False,
        _filter_docker_args=lambda args: args, _resolve_docker_env_args=lambda args: args,
        _session=SimpleNamespace(config=ConfigFactory.from_dict({}), pre_vault_config=None),
        _worker_label="w-{}", _parent_worker_label="p-{}", _services_mode=False, _bootstrap=False,
        _restricts_task_docker_args=lambda: False,
    )
    cmd = Worker._get_docker_cmd(
        worker, worker_id="w", parent_worker_id="p", docker_image="img", docker_arguments=[], python_version="3",
        conf_file="/c.conf", host_apt_cache=None, host_pip_cache=None, host_poetry_cache=None, host_ssh_cache=None,
        host_cache=None, mounted_cache=None, host_pip_dl=None, mounted_pip_dl=None, host_vcs_cache=None,
        mounted_vcs_cache=None, host_venvs_cache=None, mounted_venvs_cache=None, extra_shell_script="",
    )
    for env in ("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS=dsn", "CLEARML_AGENT_HIDE_ALL_VALUES=1"):
        assert cmd[cmd.index(env) - 1] == "-e"
    assert "--name" not in cmd


def test_reload_config_reapplies_the_masking_settings():
    calls = []
    session = SimpleNamespace(
        config=SimpleNamespace(reload=lambda: None),
        apply_secret_masking_config=lambda: calls.append(True),
    )
    Worker.reload_config(SimpleNamespace(_session=session))
    assert calls == [True]


def test_vault_settings_are_applied(monkeypatch, tmp_path):
    conf = tmp_path / "clearml.conf"
    conf.write_text("agent { apply_environment: false, apply_files: false }\n")
    _use_config_file(monkeypatch=monkeypatch, conf=conf)
    session = Session(only_load_config=True, config_file=str(conf))

    def load_vaults():
        session.config["agent"]["hide_all_values"] = True
        session.config["agent"]["hide_secrets_extra_patterns"] = ["dsn"]
        return True

    monkeypatch.setattr(session, "load_vaults", load_vaults, raising=False)
    monkeypatch.setattr(session, "load_monitoring_vault", lambda: False, raising=False)
    assert secret_masking_settings() == ([], False)
    Worker._apply_extra_configuration(SimpleNamespace(_session=session))
    patterns, hide_all = secret_masking_settings()
    assert [p.pattern for p in patterns] == ["dsn"] and hide_all is True


FILE_MASKING = 'agent { hide_secrets_extra_patterns: ["dsn"], hide_all_values: true }\n'


def test_loading_the_vaults_again_keeps_the_configuration_file_settings(monkeypatch, tmp_path):
    # the template resolver loads the vaults again for ${CLEARML_USER_VAULTS...} in a task's docker arguments
    from clearml_agent.backend_api.session.session import Session as ApiSession

    conf = tmp_path / "clearml.conf"
    conf.write_text(FILE_MASKING + "agent { hide_docker_scripts: true }\n")
    _use_config_file(monkeypatch=monkeypatch, conf=conf)
    session = Session(only_load_config=True, config_file=str(conf))
    vault = "agent { hide_all_values: false, hide_secrets_extra_patterns: [], hide_docker_scripts: false }"
    session.check_min_api_version = lambda version: True
    session.feature_set, session.user_id, session._debug = "advanced", "user", False
    session.send_request = lambda *args, **kwargs: SimpleNamespace(
        ok=True, json=lambda: {"data": {"vaults": [{"data": vault}]}})
    for _ in range(2):
        assert ApiSession.load_vaults(session)
        session.apply_secret_masking_config()
        patterns, hide_all = secret_masking_settings()
        assert [p.pattern for p in patterns] == ["dsn"] and hide_all is True
        assert worker.get_config_file_switch(session=session, key="agent.hide_docker_scripts") is True


@pytest.mark.parametrize("env", [
    {"CLEARML_AGENT__AGENT__HIDE_ALL_VALUES": "false", "CLEARML_AGENT__AGENT__HIDE_SECRETS_EXTRA_PATTERNS": "[]"},
    {"CLEARML_AGENT__AGENT": "{hide_all_values: false, hide_secrets_extra_patterns: []}"},
    {"CLEARML_AGENT__AGENT": "null"},
    {"CLEARML_AGENT__AGENT": '"x"'},
    {"CLEARML_AGENT__AGENT": "[]"},
], ids=["generic-variables", "section", "null-section", "string-section", "list-section"])
def test_the_environment_does_not_take_away_the_configuration_file_masking(env, monkeypatch, tmp_path):
    # in a task container (and a k8s pod or a Slurm job) the environment comes from the task: its docker arguments,
    # its setup script's exports
    conf = tmp_path / "clearml.conf"
    conf.write_text(FILE_MASKING + "agent { hide_docker_scripts: false, worker_name: w }\n")
    _use_config_file(monkeypatch=monkeypatch, conf=conf)
    env = dict(env, CLEARML_AGENT_HIDE_ALL_VALUES="0", CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS="x")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    session = Session(only_load_config=True, config_file=str(conf))
    patterns, hide_all = secret_masking_settings()
    # the dedicated variables still add patterns
    assert [p.pattern for p in patterns] == ["dsn", "x"] and hide_all is True
    assert session.config.get("agent.hide_docker_scripts") is False and session.config.get("agent.worker_name") == "w"


def test_the_environment_turns_masking_on_for_an_agent_configured_by_environment(monkeypatch, tmp_path):
    conf = tmp_path / "clearml.conf"
    conf.write_text("agent { worker_name: w }\n")
    _use_config_file(monkeypatch=monkeypatch, conf=conf)
    monkeypatch.setenv("CLEARML_AGENT_HIDE_ALL_VALUES", "1")
    monkeypatch.setenv("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS", "dsn tenant")
    Session(only_load_config=True, config_file=str(conf))
    patterns, hide_all = secret_masking_settings()
    assert [p.pattern for p in patterns] == ["dsn", "tenant"] and hide_all is True


def test_the_task_owner_vault_does_not_take_away_the_configuration_file_masking(monkeypatch, tmp_path):
    conf = tmp_path / "clearml.conf"
    conf.write_text(FILE_MASKING + "agent { apply_environment: true, apply_files: false }\n")
    _use_config_file(monkeypatch=monkeypatch, conf=conf)
    session = Session(only_load_config=True, config_file=str(conf))
    vault = {
        "agent": {"hide_all_values": False, "hide_secrets_extra_patterns": ["tenant"]},
        "environment": {"CLEARML_AGENT_HIDE_ALL_VALUES": "0", "CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS": ""},
    }

    def load_vaults():
        # as Session.load_vaults merges the vaults of the session's user (the task owner's, in a task container)
        session.pre_vault_config = session.config.copy()
        session.config.set_overrides(ConfigFactory.from_dict(vault))
        return True

    monkeypatch.setattr(session, "load_vaults", load_vaults, raising=False)
    monkeypatch.setattr(session, "load_monitoring_vault", lambda: False, raising=False)
    # the vault's environment section is applied to os.environ: monkeypatch removes it after the test
    for name in ENV_VARS:
        monkeypatch.setenv(name, "")
    Worker._apply_extra_configuration(SimpleNamespace(_session=session))
    assert session.config.get("agent.hide_all_values") is False and os.environ["CLEARML_AGENT_HIDE_ALL_VALUES"] == "0"
    patterns, hide_all = secret_masking_settings()
    # a vault adds patterns
    assert [p.pattern for p in patterns] == ["dsn", "tenant"] and hide_all is True


def test_the_agent_in_a_task_container_keeps_the_daemon_masking(monkeypatch, tmp_path):
    # an agent configured by environment variables
    monkeypatch.setenv("CLEARML_AGENT_HIDE_ALL_VALUES", "1")
    monkeypatch.setenv("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS", "dsn")
    configure_secret_masking()
    daemon = Worker.__new__(Worker)
    daemon._session = SimpleNamespace(
        config=ConfigFactory.from_dict({"agent": {"worker_name": "w"}}), pre_vault_config=None, access_key="key",
        secret_key="secret",
    )
    # the configuration file the agent in the container reads
    container_conf = tmp_path / "container.conf"
    assert Worker.dump_config(daemon, filename=str(container_conf))
    # the container's environment comes from the task's docker arguments, which come before the daemon's -e
    # arguments, and its setup script, which runs before the agent
    monkeypatch.setenv("CLEARML_AGENT_HIDE_ALL_VALUES", "0")
    monkeypatch.setenv("CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS", "x")
    monkeypatch.setenv("CLEARML_AGENT__AGENT__HIDE_ALL_VALUES", "false")
    _use_config_file(monkeypatch=monkeypatch, conf=container_conf)
    Session(only_load_config=True, config_file=str(container_conf))
    patterns, hide_all = secret_masking_settings()
    assert [p.pattern for p in patterns] == ["dsn", "x"] and hide_all is True


def test_the_configuration_for_the_agent_running_the_task_is_unchanged_with_masking_off(monkeypatch, tmp_path):
    daemon = Worker.__new__(Worker)
    daemon._session = SimpleNamespace(
        config=ConfigFactory.from_dict({"agent": {"worker_name": "w"}}), pre_vault_config=None, access_key="key",
        secret_key="secret",
    )
    container_conf = tmp_path / "container.conf"
    assert Worker.dump_config(daemon, filename=str(container_conf))
    agent = ConfigFactory.parse_file(str(container_conf))["agent"]
    assert "hide_all_values" not in agent and "hide_secrets_extra_patterns" not in agent
