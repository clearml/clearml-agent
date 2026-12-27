import abc
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from base64 import b64encode
from os import environ
from random import random
from threading import Lock
from typing import Text, Sequence, Mapping, Iterable, TypeVar, Callable, Tuple, Optional, Union, Set
from urllib.parse import quote

from .._vendor import attr
from .._vendor.furl import furl
from .._vendor.pathlib2 import Path

from .._vendor import six

from clearml_agent.definitions import (
    ENV_AGENT_GIT_USER,
    ENV_AGENT_GIT_PASS,
    ENV_AGENT_GIT_HOST,
    ENV_AGENT_GIT_USE_MS_ENTRA_TOKEN,
    ENV_AGENT_GIT_USE_AZURE_PAT,
    ENV_GIT_CLONE_VERBOSE,
    ENV_SSH_URL_REPLACEMENT_SCHEME,
)
from clearml_agent.helper.console import ensure_text, ensure_binary
from clearml_agent.errors import CommandFailedError
from clearml_agent.helper.base import (
    select_for_platform,
    rm_tree,
    ExecutionInfo,
    normalize_path,
    create_file_if_not_exists, safe_remove_file,
)
from clearml_agent.helper.hash import md5
from clearml_agent.helper.os.locks import FileLock
from clearml_agent.helper.process import DEVNULL, Argv, PathLike, COMMAND_SUCCESS, find_executable
from clearml_agent.session import Session


MASKED_CREDENTIAL = "********"

# matches the "user:password@" or "user@" part of a URL such as "https://user:password@host/repo.git"
# the user may be empty ("https://:token@host/repo.git"), and the password is everything up to the last "@"
# before the path, so a password containing an unquoted "@" does not get partially printed
_URL_CREDENTIALS_RE = re.compile(
    r"(?P<scheme>\b[a-zA-Z][a-zA-Z0-9+.-]*://)(?P<user>[^/@\s:'\"]*)(?::(?P<password>[^/\s'\"]*))?@"
)

# passwords that are not the secret, the access token is then passed as the user
# (e.g. "https://token@host/repo.git", "https://token:x-oauth-basic@host/repo.git")
_PLACEHOLDER_PASSWORDS = ("", "x-oauth-basic")

# matches the credentials of an authorization header, e.g. http.extraheader="Authorization: Bearer token"
_AUTHORIZATION_HEADER_RE = re.compile(r"(?P<prefix>\bAuthorization:\s*(?:Bearer|Basic)\s+)[^\s'\"]+", re.IGNORECASE)

# a shorter secret is not masked as a literal: it is replaced as a plain substring, so it would also hide
# unrelated output (a password of "1234" masks part of a commit id, "git" masks every git command).
# A password in a URL or in an authorization header is masked regardless of its length
MIN_LITERAL_SECRET_LENGTH = 8


def _mask_url_credentials(match):
    scheme, user, password = match.group("scheme", "user", "password")
    if (password or "").lower() in _PLACEHOLDER_PASSWORDS and scheme.lower().endswith(("http://", "https://")):
        # there is no real password, so the user might be an access token.
        # This is only done for http(s), the user of other URLs is not a secret (e.g. "ssh://git@host/repo.git")
        user = user and MASKED_CREDENTIAL
    if password:
        password = MASKED_CREDENTIAL
    return "{}{}{}@".format(scheme, user, "" if password is None else ":" + password)


def mask_credentials(output, secrets=()):
    # type: (Optional[Union[str, bytes]], Iterable[str]) -> Optional[Union[str, bytes]]
    """
    Mask passwords embedded in URLs (any URL, not only a specific one) and in authorization headers,
    as well as any literal secret of at least MIN_LITERAL_SECRET_LENGTH characters (and its URL-quoted form)
    appearing in `output`. Returns the same type (str or bytes) as given.
    The user of an http(s) URL without a password is masked as well, since it might be an access token.
    """
    if not output:
        return output
    is_bytes = isinstance(output, (bytes, bytearray))
    text = output.decode("utf-8", errors="replace") if is_bytes else output
    text = _URL_CREDENTIALS_RE.sub(_mask_url_credentials, text)
    text = _AUTHORIZATION_HEADER_RE.sub(r"\g<prefix>{}".format(MASKED_CREDENTIAL), text)
    for secret in secrets:
        if not secret or len(secret) < MIN_LITERAL_SECRET_LENGTH:
            continue
        for variant in {secret, quote(secret, safe="")}:
            text = text.replace(variant, MASKED_CREDENTIAL)
    return text.encode("utf-8") if is_bytes else text


class VcsFactory(object):
    """
    Creates VCS instances
    """

    GIT_SUFFIX = ".git"

    @classmethod
    def create(cls, session, execution_info, location):
        # type: (Session, ExecutionInfo, PathLike) -> VCS
        """
        Create a VCS instance for config and url
        :param session: program session
        :param execution_info: task ExecutionInfo
        :param location: (desired) clone location
        """
        url = execution_info.repository
        # We only support git, hg is deprecated
        is_git = True
        # is_git = url.endswith(cls.GIT_SUFFIX)
        vcs_cls = Git if is_git else Hg
        revision = (
            execution_info.version_num
            or execution_info.tag
            or vcs_cls.remote_branch_name(execution_info.branch or vcs_cls.main_branch)
        )
        return vcs_cls(session, url, location, revision)


# noinspection PyUnresolvedReferences
@attr.s
class RepoInfo(object):
    """
    Cloned repository information
    :param type: VCS type
    :param url: repository url
    :param branch: revision branch
    :param commit: revision number
    :param root: clone location path
    """

    type = attr.ib(type=str)
    url = attr.ib(type=str)
    branch = attr.ib(type=str)
    commit = attr.ib(type=str)
    root = attr.ib(type=str)


RType = TypeVar("RType")


@six.add_metaclass(abc.ABCMeta)
class VCS(object):
    """
    Provides overloaded utilities for handling repositories of different types
    """

    # additional environment variables for VCS commands
    COMMAND_ENV = {}

    PATCH_ADDED_FILE_RE = re.compile(r"^--- a/(?P<path>.*)")

    def __init__(self, session, url, location, revision):
        # type: (Session, Text, PathLike, Text) -> ()
        """
        Create a VCS instance for config and url
        :param session: program session
        :param url: repository url
        :param location: (desired) clone location
        :param revision: desired clone revision
        """
        self.session = session
        self.log = self.session.get_logger(
            "{}.{}".format(__name__, type(self).__name__)
        )
        self.url = url
        self.location = Text(location)
        self._revision = revision
        self.log = self.session.get_logger(__name__)

    @property
    def url_with_auth(self):
        """
        Return URL with configured user/password
        """
        return self.add_auth(self.session.config, self.url, log=self.log)

    @property
    def url_without_auth(self):
        """
        Return URL without configured user/password
        """
        return self.add_auth(self.session.config, self.url, reset_auth=True, log=self.log)

    @abc.abstractmethod
    def executable_name(self):
        """
        Name of command executable
        """
        pass

    @abc.abstractmethod
    def main_branch(self):
        """
        Name of default/main branch
        """
        pass

    @abc.abstractmethod
    def checkout_flags(self):
        # type: () -> Sequence[Text]
        """
        Command-line flags for checkout command
        """
        pass

    @abc.abstractmethod
    def patch_base(self):
        # type: () -> Sequence[Text]
        """
        Command and flags for applying patches
        """
        pass

    def patch(self, location, patch_content):
        # type: (PathLike, Text) -> bool
        """
        Apply patch repository at `location`
        """
        self.log.info("applying diff to %s" % location)

        # noinspection PyBroadException
        try:
            for match in filter(
                None, map(self.PATCH_ADDED_FILE_RE.match, patch_content.splitlines())
            ):
                file_path = None
                # noinspection PyBroadException
                try:
                    file_path = normalize_path(location, match.group("path"))
                    create_file_if_not_exists(file_path)
                except Exception:
                    if file_path:
                        self.log.warning("failed creating file for git diff (%s)" % file_path)
        except Exception:
            pass

        return_code, errors = self.call_with_stdin(
            patch_content, *self.patch_base, cwd=location
        )
        if return_code:
            self.log.error("Failed applying diff")
            lines = errors.splitlines()
            if any(l for l in lines if "no such file or directory" in l.lower()):
                self.log.warning(
                    "NOTE: files were not found when applying diff, perhaps you forgot to push your changes?"
                )
            return False
        else:
            self.log.info("successfully applied uncommitted changes")
        return True

    def clone_flags(self):
        """Command-line flags for clone command"""
        return tuple()

    @abc.abstractmethod
    def executable_not_found_error_help(self):
        # type: () -> Text
        """
        Instructions for when executable is not found
        """
        pass

    @staticmethod
    def remote_branch_name(branch):
        # type: (Text) -> Text
        """
        Creates name of remote branch from name of local/ambiguous branch.
        Returns same name by default.
        """
        return branch

    # parse scp-like git ssh URLs, e.g: git@host:user/project.git
    SSH_URL_GIT_SYNTAX = re.compile(
        r"""
        ^
        (?:(?P<user>{regular}*?)@)?
        (?P<host>{regular}*?)
        :
        (?P<path>{regular}.*)?
        $
        """.format(
            regular=r"[^/@:#]"
        ),
        re.VERBOSE,
    )

    @classmethod
    def replace_ssh_url(cls, url, replacement_scheme="https"):
        # type: (Text) -> Text
        """
        Replace SSH URL with HTTPS URL when applicable
        """

        def get_username(user_, password=None):
            """
            Remove special SSH users hg/git
            """
            return (
                None
                if user_ and user_.lower() in ["hg", "git"] and not password
                else user_
            )

        match = cls.SSH_URL_GIT_SYNTAX.match(url)
        if match:
            user, host, path = match.groups()
            return (
                furl()
                .set(scheme=replacement_scheme, username=get_username(user), host=host, path=path)
                .url
            )
        parsed_url = furl(url)
        if parsed_url.scheme == "ssh":
            return parsed_url.set(
                scheme=replacement_scheme,
                username=get_username(
                    parsed_url.username, password=parsed_url.password
                ),
            ).url
        return url

    @classmethod
    def replace_http_url(cls, url, port=None, username=None):
        # type: (Text, Optional[int], Optional[str]) -> Text
        """
        Replace HTTPS URL with SSH URL when applicable
        """
        parsed_url = furl(url)
        if parsed_url.scheme == "https":
            parsed_url.scheme = "ssh"
            parsed_url.username = username or "git"
            parsed_url.password = None
            # make sure there is no port in the final url (safe_furl support)
            # the original port was an https port, and we do not know if there is a different ssh port,
            # so we have to clear the original port specified (https) and use the default ssh schema port.
            parsed_url.port = port or None
            url = parsed_url.url
        return url

    @classmethod
    def rewrite_ssh_url(cls, url, port=None, username=None):
        # type: (Text, Optional[int], Optional[str]) -> Text
        """
        Rewrite SSH URL with custom port and username
        """
        parsed_url = furl(url)
        if parsed_url.scheme == "ssh":
            parsed_url.username = username or "git"
            parsed_url.port = port or None
            return parsed_url.url

    def _set_ssh_url(self):
        """
        Replace instance URL with SSH substitution result and report to log.
        According to ``man ssh-add``, ``SSH_AUTH_SOCK`` must be set in order for ``ssh-add`` to work.
        """
        if self.session.config.get('agent.force_git_ssh_protocol', None) and self.url:
            parsed_url = furl(self.url)
            # only apply to a specific domain (if requested)
            config_domain = \
                ENV_AGENT_GIT_HOST.get() or self.session.config.get("agent.git_host", None)
            if config_domain and config_domain != parsed_url.host:
                return
            if parsed_url.scheme == "https":
                new_url = self.replace_http_url(
                    self.url,
                    port=self.session.config.get('agent.force_git_ssh_port', None),
                    username=self.session.config.get('agent.force_git_ssh_user', None)
                )
                if new_url != self.url:
                    print("Using SSH credentials - replacing https url '{}' with ssh url '{}'".format(
                        mask_credentials(self.url), mask_credentials(new_url)))
                    self.url = new_url
                return

            # rewrite ssh URLs only if either ssh port or ssh user are forced in config
            # TODO: fix, when url is in the form of `git@domain.com:user/project.git` we will fail to get scheme
            # need to add ssh:// and replace first ":" with / , unless port is specified
            if parsed_url.scheme == "ssh" and (
                self.session.config.get('agent.force_git_ssh_port', None) or
                self.session.config.get('agent.force_git_ssh_user', None)
            ):
                new_url = self.rewrite_ssh_url(
                    self.url,
                    port=self.session.config.get('agent.force_git_ssh_port', None),
                    username=self.session.config.get('agent.force_git_ssh_user', None)
                )
                if new_url != self.url:
                    print("Using SSH credentials - ssh url '{}' with ssh url '{}'".format(
                        mask_credentials(self.url), mask_credentials(new_url)))
                    self.url = new_url
                return
            elif parsed_url.scheme == "ssh":
                return

        if not self.session.config.agent.translate_ssh:
            return

        # Try obtaining git credentials from configuration.
        # Make sure config matched host if we have a git host configured and it's different than the URL host,
        # however, we should make sure to pass the correct host if is an ssh@ URL that furl failed to parse
        ssh_git_url_match = self.SSH_URL_GIT_SYNTAX.match(self.url)
        config_user, config_pass = self._get_config_creds(
            config=self.session.config,
            full_url=self.url
            if not ssh_git_url_match
            else f"{ssh_git_url_match.groupdict().get('host')}:{ssh_git_url_match.groupdict().get('path')}",
            url_host=(ssh_git_url_match and ssh_git_url_match.groupdict().get("host")) or furl(self.url).host,
            log=self.log
        )
        if not (config_user and config_pass):
            return

        # If we have git_user / git_pass replace ssh credentials with https authentication

        repl_scheme = (
            ENV_SSH_URL_REPLACEMENT_SCHEME.get()
            or self.session.config.get("agent.translate_ssl_replacement_scheme")
            or "https"
        )
        new_url = self.replace_ssh_url(self.url, replacement_scheme=repl_scheme)
        if new_url != self.url:
            print("Using user/pass credentials - replacing ssh url '{}' with https url '{}'".format(
                mask_credentials(self.url), mask_credentials(new_url)))
            self.url = new_url

        # # if we have git_user / git_pass replace ssh credentials with https authentication
        # if (ENV_AGENT_GIT_USER.get() or self.session.config.get('agent.git_user', None)) and \
        #         (ENV_AGENT_GIT_PASS.get() or self.session.config.get('agent.git_pass', None)):
        #
        #     # only apply to a specific domain (if requested)
        #     config_domain = \
        #         ENV_AGENT_GIT_HOST.get() or self.session.config.get("agent.git_host", None)
        #     if config_domain:
        #         if config_domain != furl(self.url).host:
        #             # bail out here if we have a git_host configured and it's different than the URL host
        #             # however, we should make sure this is not an ssh@ URL that furl failed to parse
        #             ssh_git_url_match = self.SSH_URL_GIT_SYNTAX.match(self.url)
        #             if not ssh_git_url_match or config_domain != ssh_git_url_match.groupdict().get("host"):
        #                 # do not replace to ssh url
        #                 return
        #
        #     repl_scheme = (
        #         ENV_SSH_URL_REPLACEMENT_SCHEME.get()
        #         or self.session.config.get("agent.translate_ssl_replacement_scheme")
        #         or "https"
        #     )
        #     new_url = self.replace_ssh_url(self.url, replacement_scheme=repl_scheme)
        #     if new_url != self.url:
        #         print("Using user/pass credentials - replacing ssh url '{}' with https url '{}'".format(
        #             self.url, new_url))
        #         self.url = new_url

    def clone(self, branch=None):
        # type: (Text) -> None
        """
        Clone repository to destination and checking out `branch`.
        If not in debug mode, filter VCS password from output.
        """
        self._set_ssh_url()
        # if we are on linux no need for the full auth url because we use GIT_ASKPASS
        url = (
            self.url_without_auth
            if self._use_ask_pass or self._use_ms_entra_token or self._use_azure_pat
            else self.url_with_auth
        )
        clone_command = ("clone", url, self.location) + self.clone_flags()
        # clone all branches regardless of when we want to later checkout
        # if branch:
        #    clone_command += ("-b", branch)
        if self.session.debug_mode:
            self.call(*clone_command)
            return

        try:
            # get_stderr() masks credentials in both its result and the raised exception
            self._print_output(self.get_stderr(*clone_command))
        except subprocess.CalledProcessError as e:
            # In Python 3, subprocess.CalledProcessError has a `stderr` attribute,
            # but since stderr is redirect to `subprocess.PIPE` it will appear in the usual `output` attribute
            if e.output:
                self._print_output(e.output)
            raise

    def _known_secrets(self):
        # type: () -> Set[str]
        """
        Passwords that might show up in VCS commands or output: the one embedded in the task's URL,
        and the one added from the agent's configuration
        """
        secrets = set()
        # do not pass the log, add_auth() logs credentials matching info
        for url in (self.url, self.add_auth(self.session.config, self.url)):
            # noinspection PyBroadException
            try:
                password = furl(url).password
            except Exception:
                password = None
            if password:
                secrets.add(password)
        return secrets

    @staticmethod
    def _mask_called_process_error(error, secrets):
        # type: (subprocess.CalledProcessError, Iterable[str]) -> None
        if isinstance(error.cmd, (list, tuple)):
            error.cmd = [mask_credentials(str(word), secrets) for word in error.cmd]
        else:
            error.cmd = mask_credentials(error.cmd, secrets)
        error.output = mask_credentials(error.output, secrets)
        error.stderr = mask_credentials(error.stderr, secrets)

    @staticmethod
    def _print_output(output):
        print(ensure_text(output))

    def checkout(self):
        # type: () -> None
        """
        Checkout repository at specified revision
        """
        self.call("checkout", self._revision, *self.checkout_flags, cwd=self.location)

    @abc.abstractmethod
    def pull(self):
        # type: () -> None
        """
        Pull remote changes for revision
        """
        pass

    def call(self, *argv, **kwargs):
        """
        Execute argv without stdout/stdin.
        Remove stdin so git/hg can't ask for passwords.
        ``kwargs`` can override all arguments passed to subprocess.
        """
        return self._call_subprocess(self._check_call_masked, argv, **kwargs)

    def _check_call_masked(self, cmd, **kwargs):
        """
        Same as subprocess.check_call(), but stderr is forwarded line by line with credentials masked
        (unless the caller explicitly redirects stderr)
        """
        if "stderr" in kwargs:
            return subprocess.check_call(cmd, **kwargs)
        secrets = self._known_secrets()
        # when our stderr is a terminal the command gets one as well, otherwise it stops reporting progress
        terminal_fd, command_fd = self._open_stderr_terminal()
        try:
            process = subprocess.Popen(
                cmd, stderr=subprocess.PIPE if command_fd is None else command_fd, **kwargs
            )
        except Exception:
            if terminal_fd is not None:
                os.close(terminal_fd)
            raise
        finally:
            if command_fd is not None:
                os.close(command_fd)
        try:
            read_fd = process.stderr.fileno() if terminal_fd is None else terminal_fd
            pending = b""
            while True:
                try:
                    chunk = os.read(read_fd, 4096)
                except OSError:
                    # this is how linux reports that the command closed the terminal
                    chunk = b""
                # a progress line ends with "\r", forward it without waiting for the "\n"
                lines = (pending + chunk).splitlines(True)
                pending = b""
                if chunk and lines and not lines[-1].endswith((b"\r", b"\n")):
                    pending = lines.pop()
                for line in lines:
                    sys.stderr.write(mask_credentials(line.decode("utf-8", errors="replace"), secrets))
                    sys.stderr.flush()
                if not chunk:
                    break
        finally:
            if terminal_fd is None:
                process.stderr.close()
            else:
                os.close(terminal_fd)
        code = process.wait()
        if code != COMMAND_SUCCESS:
            raise subprocess.CalledProcessError(returncode=code, cmd=cmd)
        return code

    @staticmethod
    def _open_stderr_terminal():
        # type: () -> Tuple[Optional[int], Optional[int]]
        """
        If our stderr is a terminal, open a pseudo terminal to be used as the stderr of a command.
        Returns the file descriptor to read the command's stderr from and the one to pass to the command,
        or (None, None) when our stderr is not a terminal or a pseudo terminal is not available (e.g. windows)
        """
        # noinspection PyBroadException
        try:
            if not sys.stderr.isatty():
                return None, None
            import pty
            import termios
            terminal_fd, command_fd = pty.openpty()
        except Exception:
            return None, None
        # noinspection PyBroadException
        try:
            # our stderr already translates "\n" to "\r\n", do not do it twice
            attributes = termios.tcgetattr(command_fd)
            attributes[1] &= ~termios.OPOST
            termios.tcsetattr(command_fd, termios.TCSANOW, attributes)
        except Exception:
            pass
        return terminal_fd, command_fd

    def call_with_stdin(self, input_, *argv, **kwargs):
        # type: (...) -> Tuple[int, str]
        """
        Run command with `input_` as stdin
        """
        input_ = input_.encode("utf-8")
        # always add extra empty line 
        # (there is no downside, and it solves empty lines issue at end of patch cause corrupt message)
        input_ += b"\n"
        process = self._call_subprocess(
            subprocess.Popen,
            argv,
            **dict(
                kwargs,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        )
        _, stderr = process.communicate(input_)
        if stderr:
            secrets = self._known_secrets()
            stderr = mask_credentials(stderr, secrets)
            self.log.warning(
                "%s: %s", mask_credentials(str(self._get_vcs_command(argv)), secrets), stderr
            )
        return process.returncode, Text(stderr)

    def get_stderr(self, *argv, **kwargs):
        """
        Execute argv without stdout/stdin in <cwd> and get stderr output.
        Remove stdin so git/hg can't ask for passwords.
        ``kwargs`` can override all arguments passed to subprocess.
        """
        process = self._call_subprocess(
            subprocess.Popen, argv, **dict(kwargs, stderr=subprocess.PIPE, stdout=None)
        )
        _, stderr = process.communicate()
        code = process.poll()
        secrets = self._known_secrets()
        stderr = mask_credentials(stderr, secrets)
        if code == COMMAND_SUCCESS:
            return stderr
        error = subprocess.CalledProcessError(returncode=code, cmd=argv, output=stderr)
        self._mask_called_process_error(error, secrets)
        with Argv.normalize_exception():
            raise error

    def _call_subprocess(self, func, argv, **kwargs):
        # type: (Callable[..., RType], Iterable[Text], dict) ->  RType
        cwd = kwargs.pop("cwd", None)
        cwd = cwd and str(cwd)
        kwargs = dict(
            dict(
                # the credentials are masked here, see _mask_called_process_error(). Argv's censoring removes
                # the password from the URL, and the user left on its own is then masked as a possible token
                censor_password=False,
                cwd=cwd,
                stdin=DEVNULL,
                stdout=DEVNULL,
                env=dict(self.COMMAND_ENV, **environ),
            ),
            **kwargs
        )
        command = self._get_vcs_command(argv)
        secrets = self._known_secrets()
        self.log.debug("Running: %s", mask_credentials(str(list(command)), secrets))
        try:
            return command.call_subprocess(func, **kwargs)
        except subprocess.CalledProcessError as e:
            self._mask_called_process_error(e, secrets)
            raise

    def _get_vcs_command(self, argv):
        # type: (Iterable[PathLike]) -> Argv
        return Argv(self.executable_name, *argv)

    @classmethod
    def _get_config_creds(cls, config, full_url, url_host, log=None) -> Tuple[Optional[str], Optional[str]]:
        config_user = ENV_AGENT_GIT_USER.get() or config.get(f"agent.{cls.executable_name}_user", None)
        config_pass = ENV_AGENT_GIT_PASS.get() or config.get(f"agent.{cls.executable_name}_pass", None)
        config_host = ENV_AGENT_GIT_HOST.get() or config.get(f"agent.{cls.executable_name}_host", None)

        url_host = (url_host or "").lower()

        def match_host(h):
            nonlocal url_host
            return (
                full_url.startswith(h.lower())
                if config.get("agent.git_host_match_prefix", False)
                else url_host == h.lower()
            )

        result = (
            (config_user, config_pass)
            if not config_host or match_host(config_host)
            else (None, None)
        )

        extra_credentials = config.get(f"agent.{cls.executable_name}.extra_credentials", None)
        if extra_credentials and log:
            log.info(f"Scanning extra {cls.executable_name} credentials")
        for i, creds in enumerate(extra_credentials or []):
            username = creds.get("user", creds.get("username", None))
            password = creds.get("pass", creds.get("password", None))
            host = creds.get("host", None)
            if not (username and password and host):
                if log:
                    log.warning("Git extra credentials entry #{i} does not contain user, pass or host, skipping")
                continue
            if match_host(host):
                if log:
                    log.info(f"Matched extra {cls.executable_name} credentials for host {host} user {username}")
                return username, password

        return result

    @classmethod
    def add_auth(cls, config, url, reset_auth=False, log=None):
        """
        Add username and password to URL if missing from URL and present in config.
        Does not modify ssh URLs.

        :param reset_auth: If true remove the user/pass from the URL (default False)
        """
        try:
            parsed_url = furl(url)
        except ValueError:
            return url
        if parsed_url.scheme in ["", "ssh"] or (parsed_url.scheme or '').startswith("git"):
            return parsed_url.url
        if reset_auth:
            parsed_url.set(username=None, password=None)
            return parsed_url.url

        config_user, config_pass = cls._get_config_creds(config=config, full_url=url, url_host=parsed_url.host, log=log)
        if (
            (not (parsed_url.username and parsed_url.password))
            and config_user
            and config_pass
        ):
            parsed_url.set(username=config_user, password=config_pass)
        return parsed_url.url

    @abc.abstractmethod
    def info_commands(self):
        # type: () -> Mapping[Text, Argv]
        """
    `   Mapping from `RepoInfo` attribute name (except `type`) to command which acquires it
        """
        pass

    def get_repository_copy_info(self, path):
        """
        Get `RepoInfo` instance from copy of clone in `path`
        """
        path = Text(path)
        commands_result = {
            name: command.get_output(cwd=path)
            # name: subprocess.check_output(command.split(), cwd=path).decode().strip()
            for name, command in self.info_commands.items()
        }
        return RepoInfo(type=self.executable_name, **commands_result)


class Git(VCS):
    executable_name = "git"
    main_branch = ("master", "main")
    checkout_flags = ("--force",)
    COMMAND_ENV = {
        # do not prompt for password
        "GIT_TERMINAL_PROMPT": "0",
        # do not prompt for ssh key passphrase
        "GIT_SSH_COMMAND": "ssh -oBatchMode=yes",
    }

    def __init__(self, *args, **kwargs):
        super(Git, self).__init__(*args, **kwargs)

        self._use_ask_pass = False if not self.session.config.get('agent.enable_git_ask_pass', True) \
            else sys.platform == "linux"

        self._use_ms_entra_token = (
            ENV_AGENT_GIT_USE_MS_ENTRA_TOKEN.get() or self.session.config.get("agent.git_use_ms_entra_token", False)
        )

        self._use_azure_pat = (
            ENV_AGENT_GIT_USE_AZURE_PAT.get() or self.session.config.get("agent.git_use_azure_pat", False)
        )

        if self._use_ms_entra_token and self._use_azure_pat:
            print("WARNING: Git MS Extra Token and Azure PAT support are both turned on, using MS Extra Token")
            self._use_azure_pat = None

        try:
            self.call("config", "--global", "--replace-all", "safe.directory", "*", cwd=self.location)
        except:  # noqa
            pass

    @staticmethod
    def remote_branch_name(branch):
        return [
            "origin/{}".format(b) for b in ([branch] if isinstance(branch, str) else branch)
        ]

    def clone_flags(self):
        return (
            "--recursive",
            "--verbose" if ENV_GIT_CLONE_VERBOSE.get() else "--quiet"
        )

    def executable_not_found_error_help(self):
        return 'Cannot find "{}" executable. {}'.format(
            self.executable_name,
            select_for_platform(
                linux="You can install it by running: sudo apt-get install {}".format(
                    self.executable_name
                ),
                windows="You can download it here: {}".format(
                    "https://gitforwindows.org/"
                ),
            ),
        )

    def pull(self):
        self._set_ssh_url()
        fetch_args = self.session.config.get("agent.git_fetch_args")
        if not isinstance(fetch_args, (list, tuple)):
            self.log.warning(
                "agent.git_fetch_args must be a list, got %s; ignoring",
                type(fetch_args).__name__,
            )
            fetch_args = []
        self.call("fetch", *fetch_args, cwd=self.location)

    def _git_pass_auth_wrapper(self, func, *args, **kwargs):
        try:
            url_with_auth = furl(self.url_with_auth)
            password = url_with_auth.password if url_with_auth else None
            username = url_with_auth.username if url_with_auth else None
        except:  # noqa
            password = None
            username = None

        if self._use_ms_entra_token or self._use_azure_pat:
            if not password:
                print("WARNING: cannot use MS Entra Token or Azure PAT since no password was found, skipping")
            elif self._use_ms_entra_token:
                return func("-c", f'http.extraheader="Authorization: Bearer {password}"', *args, **kwargs)
            else:  # self._use_azure_pat
                b64_pat = b64encode(f":{password}".encode("utf-8")).decode("utf-8")
                self.COMMAND_ENV["AZURE_PAT_HEADER_VALUE"] = f"Authorization: Basic {b64_pat}"
                # call git command
                try:
                    ret = func(f'--config-env=http.extraheader=AZURE_PAT_HEADER_VALUE', *args, **kwargs)
                finally:
                    # delete temp password file
                    self.COMMAND_ENV.pop("AZURE_PAT_HEADER_VALUE", None)
                return ret

        # if this is not linux or we do not have a password, just run as is
        if not self._use_ask_pass or not password or not username:
            return func(*args, **kwargs)

        # create the password file
        fp, pass_file = tempfile.mkstemp(prefix='clearml_git_', suffix='.sh')
        os.close(fp)
        with open(pass_file, 'wt') as f:
            # get first letter only (username / password are the argument options)
            # then echo the correct information
            f.writelines([
                '#!/bin/bash\n',
                'c="$1"\n',
                'c="${c%"${c#?}"}"\n',
                'if [ "$c" == "u" ] || [ "$c" == "U" ]; then echo "{}"; else echo "{}"; fi\n'.format(
                    username.replace('"', '\\"'), password.replace('"', '\\"')
                )
            ])
        # mark executable
        st = os.stat(pass_file)
        os.chmod(pass_file, st.st_mode | stat.S_IEXEC)
        # let GIT use it
        self.COMMAND_ENV["GIT_ASKPASS"] = pass_file
        # call git command
        try:
            ret = func(*args, **kwargs)
        finally:
            # delete temp password file
            self.COMMAND_ENV.pop("GIT_ASKPASS", None)
            safe_remove_file(pass_file)

        return ret

    def get_stderr(self, *argv, **kwargs):
        """
        Wrapper with git password authentication
        """
        return self._git_pass_auth_wrapper(super(Git, self).get_stderr, *argv, **kwargs)

    def call_with_stdin(self, *argv, **kwargs):
        """
        Wrapper with git password authentication
        """
        return self._git_pass_auth_wrapper(super(Git, self).call_with_stdin, *argv, **kwargs)

    def call(self, *argv, **kwargs):
        """
        Wrapper with git password authentication
        """
        return self._git_pass_auth_wrapper(super(Git, self).call, *argv, **kwargs)

    def checkout(self):  # type: () -> None
        """
        Checkout repository at specified revision
        """
        revisions = [self._revision] if isinstance(self._revision, str) else self._revision
        for i, revision in enumerate(revisions):
            try:
                self.call("checkout", revision, *self.checkout_flags, cwd=self.location)
                break
            except subprocess.CalledProcessError:
                if i == len(revisions) - 1:
                    raise

        try:
            self.call("submodule", "update", "--recursive", cwd=self.location)
        except:  # noqa
            pass

    info_commands = dict(
        url=Argv(executable_name, "ls-remote", "--get-url", "origin"),
        branch=Argv(executable_name, "rev-parse", "--abbrev-ref", "HEAD"),
        commit=Argv(executable_name, "rev-parse", "HEAD"),
        root=Argv(executable_name, "rev-parse", "--show-toplevel"),
    )

    patch_base = ("apply", "--unidiff-zero",)


class Hg(VCS):
    executable_name = "hg"
    main_branch = "default"
    checkout_flags = ("--clean",)
    patch_base = ("import", "--no-commit")

    def executable_not_found_error_help(self):
        return 'Cannot find "{}" executable. {}'.format(
            self.executable_name,
            select_for_platform(
                linux="You can install it by running: sudo apt-get install {}".format(
                    self.executable_name
                ),
                windows="You can download it here: {}".format(
                    "https://www.mercurial-scm.org/wiki/Download"
                ),
            ),
        )

    def pull(self):
        self.call(
            "pull",
            self.url_with_auth,
            cwd=self.location,
            *(("-r", self._revision) if self._revision else ())
        )

    info_commands = dict(
        url=Argv(executable_name, "paths", "--verbose"),
        branch=Argv(executable_name, "--debug", "id", "-b"),
        commit=Argv(executable_name, "--debug", "id", "-i"),
        root=Argv(executable_name, "root"),
    )


# default number of seconds to wait for the vcs cache lock of a repository
DEFAULT_VCS_CACHE_LOCK_TIMEOUT_SEC = 300

# vcs cache folders created by older agent versions when the repository lock could not be acquired
# ("<name>.<md5>_<random digits>"). These are never reused, so they are safe to delete.
VCS_CACHE_ORPHAN_FOLDER_RE = re.compile(r"^.+\.[0-9a-f]{32}_[0-9e\-]+$")

# default minimum age of orphaned folders to delete (newer ones might still be in use by an older agent running alongside)
DEFAULT_VCS_CACHE_ORPHAN_MIN_AGE_SEC = 5 * 24 * 60 * 60


def cleanup_vcs_cache_orphans(session, min_age_sec=None):
    # type: (Session, Optional[float]) -> int
    """
    Remove orphaned vcs cache folders (see VCS_CACHE_ORPHAN_FOLDER_RE) older than min_age_sec
    Disabled by setting "agent.vcs_cache.cleanup_orphans" to false
    :param min_age_sec: if not provided, use "agent.vcs_cache.orphan_min_age_sec"
    :return: number of folders removed
    """
    if not session.config.get("agent.vcs_cache.cleanup_orphans", True):
        return 0

    if min_age_sec is None:
        min_age_sec = float(session.config.get(
            "agent.vcs_cache.orphan_min_age_sec", DEFAULT_VCS_CACHE_ORPHAN_MIN_AGE_SEC))

    vcs_cache_path = session.config.get("agent.vcs_cache.path", None)
    if not vcs_cache_path:
        return 0
    vcs_cache_path = Path(os.path.expandvars(vcs_cache_path)).expanduser()

    try:
        entries = list(vcs_cache_path.iterdir())
    except OSError:
        return 0

    now = time.time()
    removed = 0
    for entry in entries:
        if not VCS_CACHE_ORPHAN_FOLDER_RE.match(entry.name):
            continue
        try:
            age_sec = now - entry.stat().st_mtime
            if not entry.is_dir() or age_sec < min_age_sec:
                continue
        except OSError:
            continue
        print('Removing orphaned vcs cache folder "{}" (age {:.1f} days)'.format(entry, age_sec / (24 * 60 * 60)))
        # noinspection PyBroadException
        try:
            rm_tree(entry)
            removed += 1
        except Exception as ex:
            print('WARNING: failed removing orphaned vcs cache folder "{}": {}'.format(entry, ex))
    return removed


def clone_repository_cached(session, execution, destination):
    # type: (Session, ExecutionInfo, Path) -> Tuple[VCS, RepoInfo]
    """
    Clone a remote repository.
    :param execution: execution info
    :param destination: directory to clone to (in which a directory for the repository will be created)
    :param session: program session
    :return: repository information
    :raises: CommandFailedError if git/hg is not installed
    """
    # mock lock
    repo_lock = Lock()
    repo_lock_timeout_sec = float(session.config.get(
        "agent.vcs_cache.lock_timeout_sec", DEFAULT_VCS_CACHE_LOCK_TIMEOUT_SEC))
    repo_url = execution.repository or ''  # type: str
    parsed_url = furl(repo_url)
    no_password_url = mask_credentials(parsed_url.url)

    clone_folder_name = Path(str(furl(repo_url).path)).name  # type: str
    clone_folder = Path(destination) / clone_folder_name

    standalone_mode = session.config.get("agent.standalone_mode", False)
    # when false, clone directly into the destination folder (bypassing the vcs cache)
    use_cache = not standalone_mode
    # temporary vcs cache folder (legacy lock timeout behavior), deleted when we are done with it
    temp_cache_folder = None
    if standalone_mode:
        cached_repo_path = clone_folder
    else:
        vcs_cache_path = Path(session.config["agent.vcs_cache.path"]).expanduser()
        repo_hash = md5(ensure_binary(repo_url)).hexdigest()
        # create lock
        repo_lock = FileLock(filename=(vcs_cache_path / '{}.lock'.format(repo_hash)).as_posix())
        # noinspection PyBroadException
        try:
            print("INFO: acquiring [timeout={}s] lock for repo cache folder".format(repo_lock_timeout_sec))
            repo_lock.acquire(timeout=repo_lock_timeout_sec)
        except BaseException:
            if session.config.get("agent.vcs_cache.temp_cache_on_lock_timeout", False):
                # legacy behavior, clone into a new temporary vcs cache folder
                print('Could not lock cache folder "{}" (timeout {} sec), using temp vcs cache.'.format(
                    clone_folder_name, repo_lock_timeout_sec))
                repo_hash = '{}_{}'.format(repo_hash, str(random()).replace('.', ''))
                temp_cache_folder = vcs_cache_path / "{}.{}".format(clone_folder_name, repo_hash)
            else:
                print('Could not lock cache folder "{}" (timeout {} sec), cloning directly without vcs cache.'.format(
                    clone_folder_name, repo_lock_timeout_sec))
                use_cache = False
            # use mock lock for the context
            repo_lock = Lock()
        # select vcs cache folder
        cached_repo_path = (
            vcs_cache_path / "{}.{}".format(clone_folder_name, repo_hash) / clone_folder_name
            if use_cache else clone_folder
        )

    try:
        with repo_lock:
            vcs = VcsFactory.create(
                session, execution_info=execution, location=cached_repo_path
            )
            if not find_executable(vcs.executable_name):
                raise CommandFailedError(vcs.executable_not_found_error_help())

            if not standalone_mode and not use_cache:
                print("cloning: {}".format(no_password_url))
                rm_tree(destination)
                vcs.clone()
                if not clone_folder.is_dir():
                    raise CommandFailedError(
                        "cloning of repository failed: {} into {}".format(no_password_url, clone_folder)
                    )
                vcs.checkout()

            elif not standalone_mode:
                if session.config["agent.vcs_cache.enabled"] and cached_repo_path.exists():
                    print('Using cached repository in "{}"'.format(cached_repo_path))

                else:
                    print("cloning: {}".format(no_password_url))
                    rm_tree(cached_repo_path)
                    # We clone the entire repository, not a specific branch
                    vcs.clone()  # branch=execution.branch)

                print("pulling git")
                try:
                    vcs.pull()
                except Exception as ex:
                    print("git pull failed: {}".format(ex))
                    if (
                            session.config.get("agent.vcs_cache.enabled", False) and
                            session.config.get("agent.vcs_cache.clone_on_pull_fail", False)
                    ):
                        print("pulling git failed, re-cloning: {}".format(no_password_url))
                        rm_tree(cached_repo_path)
                        vcs.clone()
                    else:
                        raise ex
                print("pulling git completed")

                rm_tree(destination)
                shutil.copytree(Text(cached_repo_path), Text(clone_folder),
                                symlinks=select_for_platform(linux=True, windows=False),
                                ignore_dangling_symlinks=True)
                if not clone_folder.is_dir():
                    raise CommandFailedError(
                        "copying of repository failed: from {} to {}".format(
                            cached_repo_path, clone_folder
                        )
                    )

                # checkout in the newly copy destination
                vcs.location = Text(clone_folder)
                vcs.checkout()
    finally:
        if temp_cache_folder:
            print('Removing temp vcs cache folder "{}"'.format(temp_cache_folder))
            rm_tree(temp_cache_folder)

    repo_info = vcs.get_repository_copy_info(clone_folder)

    # make sure we have no user/pass in the returned repository structure
    repo_info = attr.evolve(repo_info, url=no_password_url)

    return vcs, repo_info


def fix_package_import_diff_patch(entry_script_file):
    # noinspection PyBroadException
    try:
        with open(entry_script_file, 'rt') as f:
            lines = f.readlines()
    except Exception:
        return
    # make sure we are the first import (i.e. we patched the source code)
    if len(lines or []) < 2 or not lines[0].strip().startswith('from clearml ') or 'Task.init' not in lines[1]:
        return

    original_lines = lines
    # skip over the first two lines, they are ours
    # then skip over empty or comment lines
    lines = [(i, line.split('#', 1)[0].rstrip()) for i, line in enumerate(lines)
             if i >= 2 and line.strip('\r\n\t ') and not line.strip().startswith('#')]

    # remove triple quotes ' """ '
    nested_c = -1
    skip_lines = []
    for i, line_pair in enumerate(lines):
        for _ in line_pair[1].split('"""')[1:]:
            if nested_c >= 0:
                skip_lines.extend(list(range(nested_c, i + 1)))
                nested_c = -1
            else:
                nested_c = i
    # now select all the
    lines = [pair for i, pair in enumerate(lines) if i not in skip_lines]

    from_future = re.compile(r"^from[\s]*__future__[\s]*")
    import_future = re.compile(r"^import[\s]*__future__[\s]*")
    # test if we have __future__ import
    found_index = -1
    for a_i, (_, a_line) in enumerate(lines):
        if found_index >= a_i:
            continue
        if from_future.match(a_line) or import_future.match(a_line):
            found_index = a_i
            # check the last import block
            i, line = lines[found_index]
            # wither we have \\ character at the end of the line or the line is indented
            parenthesized_lines = '(' in line and ')' not in line
            while line.endswith('\\') or parenthesized_lines:
                found_index += 1
                i, line = lines[found_index]
                if ')' in line:
                    break

        else:
            break

    # no imports found
    if found_index < 0:
        return

    # now we need to move back the patched two lines
    entry_line = lines[found_index][0]
    new_lines = original_lines[2:entry_line + 1] + original_lines[0:2] + original_lines[entry_line + 1:]
    # noinspection PyBroadException
    try:
        with open(entry_script_file, 'wt') as f:
            f.writelines(new_lines)
    except Exception:
        return


def _locate_future_import(lines):
    # type: (list[str]) -> int
    """
    :param lines: string lines of a python file
    :return: line index of the last __future_ import. return -1 if no __future__ was found
    """
    # skip over the first two lines, they are ours
    # then skip over empty or comment lines
    lines = [(i, line.split('#', 1)[0].rstrip()) for i, line in enumerate(lines)
             if line.strip('\r\n\t ') and not line.strip().startswith('#')]

    # remove triple quotes ' """ '
    nested_c = -1
    skip_lines = []
    for i, line_pair in enumerate(lines):
        for _ in line_pair[1].split('"""')[1:]:
            if nested_c >= 0:
                skip_lines.extend(list(range(nested_c, i + 1)))
                nested_c = -1
            else:
                nested_c = i
    # now select all the
    lines = [pair for i, pair in enumerate(lines) if i not in skip_lines]

    from_future = re.compile(r"^from[\s]*__future__[\s]*")
    import_future = re.compile(r"^import[\s]*__future__[\s]*")
    # test if we have __future__ import
    found_index = -1
    for a_i, (_, a_line) in enumerate(lines):
        if found_index >= a_i:
            continue
        if from_future.match(a_line) or import_future.match(a_line):
            found_index = a_i
            # check the last import block
            i, line = lines[found_index]
            # wither we have \\ character at the end of the line or the line is indented
            parenthesized_lines = '(' in line and ')' not in line
            while line.endswith('\\') or parenthesized_lines:
                found_index += 1
                i, line = lines[found_index]
                if ')' in line:
                    break

        else:
            break

    return found_index if found_index < 0 else lines[found_index][0]


def patch_add_task_init_call(local_filename):
    if not local_filename or not Path(local_filename).is_file() or not str(local_filename).lower().endswith(".py"):
        return

    idx_a = 0
    # find the right entry for the patch if we have a local file (basically after __future__
    try:
        with open(local_filename, 'rt') as f:
            lines = f.readlines()
    except Exception as ex:
        print("Failed patching entry point file {}: {}".format(local_filename, ex))
        return

    future_found = _locate_future_import(lines)
    if future_found >= 0:
        idx_a = future_found + 1

    # check if we have not already patched it, no need to add another one
    if len(lines or []) >= idx_a + 2 and lines[idx_a].strip().startswith('from clearml ') and 'Task.init' in lines[
        idx_a + 1]:
        print("File {} already patched with Task.init()".format(local_filename))
        return

    patch = [
        "from clearml import Task\n",
        "(__name__ != \"__main__\") or Task.init()\n",
    ]
    lines = lines[:idx_a] + patch + lines[idx_a:]
    # noinspection PyBroadException
    try:
        with open(local_filename, 'wt') as f:
            f.writelines(lines)
    except Exception as ex:
        print("Failed patching entry point file {}: {}".format(local_filename, ex))
        return

    print("Force clearml Task.init patch adding to entry point script: {}".format(local_filename))
