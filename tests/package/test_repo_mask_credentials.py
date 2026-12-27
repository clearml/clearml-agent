import logging
import os
import subprocess
import sys
import textwrap

import pytest
from pathlib2 import Path

from clearml_agent.commands.worker import Worker
from clearml_agent.errors import CommandFailedError
from clearml_agent.external.pyhocon import ConfigFactory
from clearml_agent.helper.repo import Git, MASKED_CREDENTIAL, mask_credentials


DEFAULT_AGENT_CONF = Path(__file__).resolve().parents[2] / "clearml_agent/backend_api/config/default/agent.conf"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """
    Creating a Git instance runs "git config --global --replace-all safe.directory *",
    keep it away from the real user config
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.mark.parametrize(
    "output,secrets,expected",
    [
        pytest.param(
            "fatal: unable to access 'http://user:s3cret@gitlab.local/user/repo.git/': Failed",
            (),
            "fatal: unable to access 'http://user:{}@gitlab.local/user/repo.git/': Failed".format(MASKED_CREDENTIAL),
            id="url-in-git-error",
        ),
        pytest.param(
            "remote: https://oauth2:tok-en.123@gitlab.local:8443/a.git and git+https://u:p@h/b.git",
            (),
            "remote: https://oauth2:{m}@gitlab.local:8443/a.git and git+https://u:{m}@h/b.git".format(
                m=MASKED_CREDENTIAL
            ),
            id="multiple-urls-with-port-and-scheme-prefix",
        ),
        pytest.param(
            "ssh://git@gitlab.local/repo.git git@gitlab.local:repo.git https://gitlab.local/repo.git",
            (),
            "ssh://git@gitlab.local/repo.git git@gitlab.local:repo.git https://gitlab.local/repo.git",
            id="ssh-user-unchanged",
        ),
        pytest.param(
            "https://tok3n@gitlab.local/a.git and git+http://tok3n@gitlab.local:8080/b.git@branch",
            (),
            "https://{m}@gitlab.local/a.git and git+http://{m}@gitlab.local:8080/b.git@branch".format(
                m=MASKED_CREDENTIAL
            ),
            id="token-as-user",
        ),
        pytest.param(
            "fatal: could not read Password for 'https://tok3n@gitlab.local': terminal prompts disabled",
            (),
            "fatal: could not read Password for 'https://{}@gitlab.local': terminal prompts disabled".format(
                MASKED_CREDENTIAL
            ),
            id="token-as-user-in-git-error",
        ),
        pytest.param(
            "https://tok3n:@gitlab.local/a.git https://tok3n:x-oauth-basic@gitlab.local/b.git",
            (),
            "https://{m}:@gitlab.local/a.git https://{m}:{m}@gitlab.local/b.git".format(m=MASKED_CREDENTIAL),
            id="token-as-user-with-placeholder-password",
        ),
        pytest.param(
            "remote: the token my-token is not valid",
            ("my-token",),
            "remote: the token {} is not valid".format(MASKED_CREDENTIAL),
            id="literal-secret",
        ),
        pytest.param(
            "HEAD is now at 1234abc init. Run git switch - to go back",
            ("1234", "git"),
            "HEAD is now at 1234abc init. Run git switch - to go back",
            id="short-literal-secret-unchanged",
        ),
        pytest.param(
            "fatal: unable to access 'https://user:1234@gitlab.local/git/repo.git/' at 1234abc",
            ("1234", "git"),
            "fatal: unable to access 'https://user:{}@gitlab.local/git/repo.git/' at 1234abc".format(
                MASKED_CREDENTIAL
            ),
            id="short-password-in-url",
        ),
        pytest.param(
            '-c http.extraheader="Authorization: Bearer abc" and authorization: basic dXNlcjoxMjM0',
            (),
            '-c http.extraheader="Authorization: Bearer {m}" and authorization: basic {m}'.format(
                m=MASKED_CREDENTIAL
            ),
            id="authorization-header",
        ),
        pytest.param(
            "url is https://gitlab.local/p%40ss%2Fword",
            ("p@ss/word",),
            "url is https://gitlab.local/{}".format(MASKED_CREDENTIAL),
            id="url-quoted-secret",
        ),
        pytest.param(
            b"fatal: 'http://user:s3cret@gitlab.local/repo.git'",
            (),
            "fatal: 'http://user:{}@gitlab.local/repo.git'".format(MASKED_CREDENTIAL).encode(),
            id="bytes",
        ),
        pytest.param(
            "https://:tok3n@dev.azure.com/org/project/_git/repo",
            (),
            "https://:{}@dev.azure.com/org/project/_git/repo".format(MASKED_CREDENTIAL),
            id="empty-username",
        ),
        pytest.param(
            "fatal: unable to access 'https://user:p@ss@gitlab.local/repo.git/': Failed",
            (),
            "fatal: unable to access 'https://user:{}@gitlab.local/repo.git/': Failed".format(MASKED_CREDENTIAL),
            id="at-sign-in-password",
        ),
        pytest.param(
            "https://gitlab.local:8443/repo.git@v1 git+https://gitlab.local/repo.git@branch file:///C:/a@b",
            (),
            "https://gitlab.local:8443/repo.git@v1 git+https://gitlab.local/repo.git@branch file:///C:/a@b",
            id="at-sign-without-credentials-unchanged",
        ),
        pytest.param(None, ("x",), None, id="none"),
        pytest.param(b"", ("x",), b"", id="empty"),
    ],
)
def test_mask_credentials(output, secrets, expected):
    assert mask_credentials(output, secrets) == expected


class _Config(dict):
    agent = type("agent", (), {"translate_ssh": False})

    def get(self, key, default=None):
        return super().get(key, default)


class _Session(object):
    def __init__(self, config, debug_mode=False):
        self.config = _Config(config)
        self.debug_mode = debug_mode

    @staticmethod
    def get_logger(name):
        return logging.getLogger(name)


@pytest.fixture
def fake_git(tmp_path):
    """
    A "git" executable that fails the same way an old git client does, echoing the full URL with credentials
    """
    script = tmp_path / "fake_git"
    script.write_text(textwrap.dedent("""\
        #!{python}
        import sys
        args = sys.argv[1:]
        url = next((a for a in args if "://" in a), "<no url>")
        sys.stderr.write("fatal: unable to access '{{}}/': Failed to connect\\n".format(url))
        sys.exit(128)
    """.format(python=sys.executable)))
    script.chmod(0o755)
    return str(script)


@pytest.mark.parametrize("debug_mode", [False, True], ids=["normal", "debug-mode"])
def test_failed_clone_does_not_leak_config_password(fake_git, tmp_path, capfd, debug_mode):
    session = _Session(
        {"agent.git_user": "git_user", "agent.git_pass": "s3cret-Pass", "agent.enable_git_ask_pass": False},
        debug_mode=debug_mode,
    )
    vcs = Git(session, "http://gitlab.local/git_user/repo.git", tmp_path / "repo", "master")
    vcs.executable_name = fake_git

    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        vcs.clone()

    out, err = capfd.readouterr()
    error = exc_info.value
    for text in (out, err, str(error), str(error.output), str(error.cmd)):
        assert "s3cret-Pass" not in text
    assert "git_user:{}@gitlab.local".format(MASKED_CREDENTIAL) in out + err
    # the failed command still tells which user was tried
    assert "git_user:{}@gitlab.local".format(MASKED_CREDENTIAL) in str(error.cmd)


TASK_URL_SECRET = "task-url-s3cret"
# the repository URL of a task containing the secret, and the way the agent should print it
TASK_URLS = pytest.mark.parametrize(
    "url,masked_url",
    [
        pytest.param(
            "https://repo-user:{}@gitlab.local/org/repo.git".format(TASK_URL_SECRET),
            "https://repo-user:{}@gitlab.local/org/repo.git".format(MASKED_CREDENTIAL),
            id="password",
        ),
        pytest.param(
            "https://{}@gitlab.local/org/repo.git".format(TASK_URL_SECRET),
            "https://{}@gitlab.local/org/repo.git".format(MASKED_CREDENTIAL),
            id="token-as-user",
        ),
    ],
)
DOCKER_SECRET = "docker-s3cret"


class _DefaultConfSession(object):
    """
    Session with the default agent configuration
    """
    debug_mode = False
    pre_vault_config = None

    def __init__(self, **overrides):
        self.config = ConfigFactory.from_dict({"agent": ConfigFactory.parse_file(str(DEFAULT_AGENT_CONF))})
        for key, value in overrides.items():
            self.config.put(key, value)

    @staticmethod
    def get_logger(name):
        return logging.getLogger(name)


class _Namespace(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Task(object):
    id = "task-id"

    def __init__(self, repository):
        script = dict(repository=repository, branch="master", entry_point="script.py", working_dir=".")
        self.script = _Namespace(diff=None, to_dict=lambda: dict(script))
        self.execution = _Namespace(
            docker_cmd="ubuntu:22.04 -e CLEARML_AGENT_GIT_PASS={}".format(DOCKER_SECRET)
        )
        self.failed_calls = []

    def failed(self, **kwargs):
        self.failed_calls.append(kwargs)


@pytest.fixture
def worker(tmp_path):
    worker = Worker.__new__(Worker)
    worker._session = _DefaultConfSession(**{"agent.vcs_cache.path": str(tmp_path / "vcs-cache")})
    worker._standalone_mode = False
    worker.worker_id = "test-worker"
    return worker


@TASK_URLS
def test_execution_info_printout_masks_task_url_credentials(worker, capfd, url, masked_url):
    execution = worker.get_execution_info(_Task(url))

    out, err = capfd.readouterr()
    assert TASK_URL_SECRET not in out + err
    assert "repository = {}".format(masked_url) in out
    # only the printout is masked, the clone still needs the credentials
    assert execution.repository == url


@TASK_URLS
@pytest.mark.parametrize("ask_pass", [True, False], ids=["git-ask-pass", "url-with-auth"])
def test_failed_clone_does_not_leak_task_url_credentials(
    worker, fake_git, monkeypatch, tmp_path, capfd, caplog, ask_pass, url, masked_url
):
    monkeypatch.setattr(Git, "executable_name", fake_git)
    worker._session.config.put("agent.enable_git_ask_pass", ask_pass)
    caplog.set_level(logging.DEBUG)
    task = _Task(url)

    execution = worker.get_execution_info(task)
    with pytest.raises(CommandFailedError) as exc_info:
        worker.get_repo_info(execution, task, str(tmp_path / "venv"))

    out, err = capfd.readouterr()
    error = str(exc_info.value)
    # the commands logged in debug mode. Only the VCS logger is checked: the one in helper.process gets the
    # unmasked command, but it does not propagate and has no handlers, so the agent never emits it
    debug_log = "\n".join(record.getMessage() for record in caplog.records if record.name == Git.__module__)
    assert "clone" in debug_log
    for text in (out, err, debug_log, error):
        assert TASK_URL_SECRET not in text
        assert DOCKER_SECRET not in text
    assert "cloning: {}".format(masked_url) in out
    assert "Repository cloning failed" in out
    if not ask_pass:
        # the URL of the failed command is masked the same way, i.e. the user of user:password is still there
        assert "'clone', '{}'".format(masked_url) in out
    assert "repository='{}'".format(masked_url) in error
    assert task.failed_calls


@pytest.mark.parametrize(
    "config,url",
    [
        pytest.param(
            {"agent.force_git_ssh_protocol": True},
            "https://repo-user:{}@gitlab.local/org/repo.git".format(TASK_URL_SECRET),
            id="https-to-ssh",
        ),
        pytest.param(
            {"agent.force_git_ssh_protocol": True},
            "https://{}@gitlab.local/org/repo.git".format(TASK_URL_SECRET),
            id="https-token-as-user-to-ssh",
        ),
        pytest.param(
            {"agent.force_git_ssh_protocol": True, "agent.force_git_ssh_port": 2222},
            "ssh://git:{}@gitlab.local/org/repo.git".format(TASK_URL_SECRET),
            id="ssh-to-ssh",
        ),
        pytest.param(
            {"agent.git_user": "git_user", "agent.git_pass": "s3cret-Pass"},
            "ssh://deploy:{}@gitlab.local/org/repo.git".format(TASK_URL_SECRET),
            id="ssh-to-https",
        ),
    ],
)
def test_url_replacement_message_masks_task_url_credentials(tmp_path, capfd, config, url):
    vcs = Git(_DefaultConfSession(**config), url, tmp_path / "repo", "master")

    vcs._set_ssh_url()

    out, err = capfd.readouterr()
    assert vcs.url != url
    assert "Using " in out
    assert "{}@gitlab.local".format(MASKED_CREDENTIAL) in out
    assert TASK_URL_SECRET not in out + err



class _Terminal(object):
    """
    Stands for sys.stderr when the agent runs in a terminal
    """
    def __init__(self):
        self.written = []

    @staticmethod
    def isatty():
        return True

    def write(self, text):
        self.written.append(text)

    def flush(self):
        pass


@pytest.mark.parametrize("in_terminal", [True, False], ids=["terminal", "no-terminal"])
def test_command_stderr_is_a_terminal_when_running_in_one(tmp_path, monkeypatch, capfd, caplog, in_terminal):
    # no log record during the call: with live logging (log_cli) pytest suspends the capturing to print it,
    # and puts its own sys.stderr back in place of the terminal when it resumes
    caplog.set_level(logging.INFO)
    pty = pytest.importorskip("pty")
    try:
        for fd in pty.openpty():
            os.close(fd)
    except OSError:
        pytest.skip("no pseudo terminal available")
    # reports whether stderr is a terminal (git only shows its progress in one), followed by a progress report
    script = tmp_path / "fake_git"
    script.write_text(textwrap.dedent("""\
        #!{python}
        import os, sys
        sys.stderr.write("terminal\\n" if os.isatty(2) else "no terminal\\n")
        sys.stderr.write("Receiving objects:  50%\\rReceiving objects: 100%, done.\\n")
        sys.stderr.write("From {{}}".format(sys.argv[-1]))
    """.format(python=sys.executable)))
    script.chmod(0o755)
    vcs = Git(_Session({"agent.enable_git_ask_pass": False}), "http://gitlab.local/repo.git", tmp_path, "master")
    vcs.executable_name = str(script)
    terminal = _Terminal()
    if in_terminal:
        monkeypatch.setattr(sys, "stderr", terminal)

    vcs.call("fetch", "http://git_user:s3cret-Pass@gitlab.local/repo.git", cwd=tmp_path)

    written = terminal.written if in_terminal else capfd.readouterr().err.splitlines(True)
    assert written == [
        "terminal\n" if in_terminal else "no terminal\n",
        # each progress update is forwarded on its own
        "Receiving objects:  50%\r",
        "Receiving objects: 100%, done.\n",
        "From http://git_user:{}@gitlab.local/repo.git".format(MASKED_CREDENTIAL),
    ]
