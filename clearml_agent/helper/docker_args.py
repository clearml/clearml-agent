import re
import shlex
from typing import Tuple, List, TYPE_CHECKING, Optional
from urllib.parse import urlunparse, urlparse

from clearml_agent.definitions import (
    ENV_AGENT_GIT_PASS,
    ENV_AGENT_SECRET_KEY,
    ENV_AWS_SECRET_KEY,
    ENV_AZURE_ACCOUNT_KEY,
    ENV_AGENT_AUTH_TOKEN,
    ENV_DOCKER_IMAGE,
    ENV_DOCKER_ARGS_HIDE_ENV,
    ENV_FORCE_HOST_MACHINE_IP,
)
from clearml_agent.helper.sdk_client.utilities.networking import get_private_ip
from clearml_agent.helper.os.networking import TcpPorts
from clearml_agent.helper.custom_template import CustomTemplate, TemplateResolver

if TYPE_CHECKING:
    from clearml_agent.session import Session


# Env var names that look like credentials (e.g. ANTHROPIC_API_KEY, HF_TOKEN, DB_PASSWORD). Vault `environment`
# sections and extra_docker_arguments carry arbitrary user secrets whose names are not known in advance.
_SECRET_WORD = r"(?:key|secret|token|pass|credential)"
_SECRET_NAME = r"[A-Za-z0-9_]*{}[A-Za-z0-9_]*".format(_SECRET_WORD)
_SECRET_ENV_NAME_RE = re.compile(r"(?i)^{}$".format(_SECRET_NAME))
# One shell word: quoted, a $(...) substitution, or a bare run up to a separator.
_SHELL_VALUE = r"(?:'[^'\n]*'|\"[^\"\n]*\"|\$\([^)\n]*\)|[^\s\"',;\]|&<>]+)"
# Spaces between a flag and its value, including a `\` line continuation
_SHELL_SPACE = r"(?:[ \t]|\\\n)+"
_SECRET_ASSIGNMENT_RE = re.compile(r"(?i)\b({})(\\?=){}".format(_SECRET_NAME, _SHELL_VALUE))
# `--password X`, `--token=X`, `--api-key X`. `--password-stdin` takes no value. Flags that only look like
# credentials (`--keyserver`) are masked too: in a printout a false positive costs less than a leak.
_SECRET_FLAG_RE = re.compile(r"(?i)((?<!\S)--[A-Za-z0-9_-]*{}[A-Za-z0-9_-]*(?<!-stdin)(?:{}|=))(?!-){}".format(
    _SECRET_WORD, _SHELL_SPACE, _SHELL_VALUE
))
# `docker login -u user -p X` (podman, helm registry, oras...); outside a login command `-p` is usually a port.
_LOGIN_SHORT_PASSWORD_RE = re.compile(r"((?<!\S)login(?!\S)(?:[^\n;|&]|\\\n)*?\s-p(?:{}|=)?){}".format(
    _SHELL_SPACE, _SHELL_VALUE
))
# `curl -u user:password`
_USER_PASSWORD_RE = re.compile(r"((?<!\S)(?:-u|--user){}[^\s:'\"]+:)(?!//)[^\s'\"]+".format(_SHELL_SPACE))
# `echo X | docker login --password-stdin`: the password is whatever is echoed into the pipe.
_PASSWORD_STDIN_RE = re.compile(r"(\b(?:echo|printf)\b)[^|\n;&]*(\|[^\n;&]*--password-stdin)")
# `... --password-stdin <<< X`, `gh auth login --with-token <<< X`
_HERE_STRING_RE = re.compile(r"(<<<\s*){}".format(_SHELL_VALUE))
# `https://user:password@host`, `redis://:password@host` anywhere in the text (git clone, pip --index-url)
_URL_PASSWORD_RE = re.compile(r"(\b[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@'\"]*:)[^\s/@'\"]+@")
# `Authorization: Bearer X`, `PRIVATE-TOKEN: X`, `X-Api-Key: X` headers
_SECRET_HEADER_RE = re.compile(
    r"(?i)(\b(?:authorization|[A-Za-z0-9-]*{}[A-Za-z0-9-]*):[ \t]+(?:(?:bearer|basic|token)[ \t]+)?)[^\s'\"]+".format(
        _SECRET_WORD
    )
)


def sanitize_secrets_in_text(s: str) -> str:
    """
    Masks credentials in free text (bash scripts, embedded clearml.conf snippets) where the names are not known:
    NAME=VALUE assignments and command line flags whose name looks like a credential, login passwords passed with
    -p, curl -u user:password, text piped into --password-stdin or passed as a here-string, passwords in URLs
    and credential headers.
    """
    s = _URL_PASSWORD_RE.sub("\\1********@", s)
    s = _SECRET_HEADER_RE.sub("\\1********", s)
    s = _USER_PASSWORD_RE.sub("\\1********", s)
    s = _SECRET_ASSIGNMENT_RE.sub("\\1\\2********", s)
    s = _SECRET_FLAG_RE.sub("\\1********", s)
    s = _LOGIN_SHORT_PASSWORD_RE.sub("\\1********", s)
    s = _HERE_STRING_RE.sub("\\1********", s)
    return _PASSWORD_STDIN_RE.sub("\\1 ******** \\2", s)


def sanitize_urls(s: str) -> Tuple[str, bool]:
    """
    Replaces passwords in URLs with asterisks.
    Returns the sanitized string and a boolean indicating whether sanitation was performed.
    """
    regex = re.compile("^([^:]*:)[^@]+(.*)$")
    tokens = re.split(r"\s", s)
    changed = False
    for k in range(len(tokens)):
        if "@" in tokens[k]:
            res = urlparse(tokens[k])
            if regex.match(res.netloc):
                changed = True
                tokens[k] = urlunparse((
                    res.scheme,
                    regex.sub("\\1********\\2", res.netloc),
                    res.path,
                    res.params,
                    res.query,
                    res.fragment
                ))
    return " ".join(tokens) if changed else s, changed


class DockerArgsSanitizer:
    _machine_ip = None

    @classmethod
    def sanitize_docker_command(cls, session, docker_command):
        # type: (Session, List[str]) -> List[str]
        if not docker_command:
            return docker_command

        enabled = (
            session.config.get('agent.hide_docker_command_env_vars.enabled', False) or ENV_DOCKER_ARGS_HIDE_ENV.get()
        )
        if not enabled:
            return docker_command

        keys = set(session.config.get('agent.hide_docker_command_env_vars.extra_keys', []))
        if ENV_DOCKER_ARGS_HIDE_ENV.get():
            keys.update(shlex.split(ENV_DOCKER_ARGS_HIDE_ENV.get().strip()))
        keys.update(
            ENV_AGENT_GIT_PASS.vars,
            ENV_AGENT_SECRET_KEY.vars,
            ENV_AWS_SECRET_KEY.vars,
            ENV_AZURE_ACCOUNT_KEY.vars,
            ENV_AGENT_AUTH_TOKEN.vars,
        )

        parse_embedded_urls = bool(session.config.get(
            'agent.hide_docker_command_env_vars.parse_embedded_urls', True
        ))

        skip_next = False
        result = docker_command[:]
        for i, item in enumerate(docker_command):
            if skip_next:
                skip_next = False
                continue
            try:
                if item in ("-e", "--env"):
                    key, sep, val = result[i + 1].partition("=")
                    if not sep:
                        continue
                    if key in ENV_DOCKER_IMAGE.vars:
                        # special case - this contains a complete docker command
                        val = " ".join(cls.sanitize_docker_command(session, re.split(r"\s", val)))
                    elif key in keys or _SECRET_ENV_NAME_RE.match(key):
                        val = "********"
                    elif parse_embedded_urls:
                        val = sanitize_urls(val)[0]
                    result[i + 1] = "{}={}".format(key, val)
                    skip_next = True
                elif parse_embedded_urls and not item.startswith("-"):
                    item, changed = sanitize_urls(item)
                    if changed:
                        result[i] = item
            except (KeyError, TypeError):
                pass

        # setup scripts (extra_docker_shell_script, docker_init_bash_script) are embedded in the command
        return [sanitize_secrets_in_text(item) if isinstance(item, str) else item for item in result]

    @staticmethod
    def get_list_of_switches(docker_args: List[str]) -> List[str]:
        args = []
        for token in docker_args:
            if token.strip().startswith("-"):
                args += [token.strip().split("=")[0].lstrip("-")]

        return args

    @staticmethod
    def filter_switches(
            docker_args: List[str],
            exclude_switches: List[str] = None,
            include_switches: List[str] = None
    ) -> List[str]:

        assert not (include_switches and exclude_switches), "Either include_switches or exclude_switches but not both"

        # shortcut if we are sure we have no matches
        if not include_switches and (
                not exclude_switches or not any("-{}".format(s) in " ".join(docker_args) for s in exclude_switches)):
            return docker_args

        args = []
        in_switch_args = True if not include_switches else False

        for token in docker_args:
            if token.strip().startswith("-"):
                if "=" in token:
                    switch = token.strip().split("=")[0]
                    in_switch_args = False
                else:
                    switch = token
                    in_switch_args = True

                if not include_switches and switch.lstrip("-") in exclude_switches:
                    # if in excluded, skip the switch and following arguments
                    in_switch_args = False
                elif not exclude_switches and switch.lstrip("-") not in include_switches:
                    # if in excluded, skip the switch and following arguments
                    in_switch_args = False
                else:
                    args += [token]

            elif in_switch_args:
                args += [token]
            else:
                # this is the switch arguments we need to skip
                pass

        return args

    @staticmethod
    def _switch_values(docker_args: List[str], switch: str) -> List[str]:
        """
        Return every value passed to `switch` in docker_args.

        The value is taken verbatim (never stripped), so a whitespace-only value such as
        `--entrypoint=" "` is reported as " " rather than "" - a whitespace entrypoint is a real
        (if broken) override, not a request to clear the image default, so callers must not treat
        it as empty.
        """
        values = []
        for i, token in enumerate(docker_args):
            if token is None:
                continue
            stripped = token.strip()
            if not stripped.startswith("-") or stripped.lstrip("-").split("=")[0] != switch:
                continue
            if "=" in token:
                values.append(token.split("=", 1)[1])
            elif i + 1 < len(docker_args):
                values.append(docker_args[i + 1])
        return values

    @staticmethod
    def _drop_stray_empty_tokens(docker_args: List[str]) -> List[str]:
        """
        Drop empty-string tokens, keeping the empty value that belongs to a space-form
        --entrypoint.

        docker treats a bare "" as a positional argument (an empty image reference), so forwarding a
        stray "" makes `docker run` fail with "invalid reference format". The single exception is the
        "" that follows a space-form `--entrypoint`: `--entrypoint ""` clears the image's built-in
        ENTRYPOINT, so that value must survive - dropping it would shift the following token into
        becoming --entrypoint's value.
        """
        result = []
        for i, token in enumerate(docker_args):
            if token is None:
                continue
            if token != "":
                result.append(token)
                continue
            prev = docker_args[i - 1] if i > 0 else None
            prev_stripped = prev.strip() if isinstance(prev, str) else ""
            is_entrypoint_value = (
                prev_stripped.startswith("-")
                and "=" not in prev_stripped
                and prev_stripped.lstrip("-") == "entrypoint"
            )
            if is_entrypoint_value:
                result.append(token)
        return result

    @staticmethod
    def merge_docker_args(
            config, task_docker_arguments: List[str], extra_docker_arguments: List[str]
    ) -> Tuple[List[str], List[str]]:
        forbidden_switches = config.get("agent.forbidden_docker_args", [])
        present = set()
        for args in (task_docker_arguments, extra_docker_arguments):
            if not args:
                continue
            switches = set(DockerArgsSanitizer.get_list_of_switches(args)) & set(forbidden_switches)
            for switch in switches:
                # an explicit empty --entrypoint (--entrypoint "" / --entrypoint=) doesn't override
                # the agent's own startup command, it only clears the image's built-in ENTRYPOINT, so
                # it's harmless and is kept rather than stripped. This carve-out is entrypoint-specific
                # on purpose: an empty value of any other forbidden switch is not inherently harmless,
                # so those are still stripped and the block-list keeps enforcing them.
                if switch == "entrypoint":
                    values = DockerArgsSanitizer._switch_values(args, switch)
                    if values and all(v == "" for v in values):
                        continue
                present.add(switch)
        stripped_switches = sorted(present)
        if stripped_switches:
            if task_docker_arguments:
                task_docker_arguments = DockerArgsSanitizer.filter_switches(
                    task_docker_arguments, exclude_switches=stripped_switches)
            if extra_docker_arguments:
                extra_docker_arguments = DockerArgsSanitizer.filter_switches(
                    extra_docker_arguments, exclude_switches=stripped_switches)

        base_cmd = []
        # currently only resolving --network, --ipc, --privileged
        override_switches = config.get(
            "agent.protected_docker_extra_args",
            ["privileged", "security-opt", "network", "ipc"]
        )

        # _drop_stray_empty_tokens removes empty-string tokens (which docker would reject as a bare
        # positional) while preserving the "" that is the value of a kept --entrypoint
        if config.get("agent.docker_args_extra_precedes_task", True):
            switches = []
            if extra_docker_arguments:
                switches = DockerArgsSanitizer.get_list_of_switches(extra_docker_arguments)
                switches = list(set(switches) & set(override_switches))
                base_cmd += DockerArgsSanitizer._drop_stray_empty_tokens(
                    [str(a) for a in extra_docker_arguments if a is not None])
            if task_docker_arguments:
                docker_arguments = DockerArgsSanitizer.filter_switches(task_docker_arguments, switches)
                base_cmd += DockerArgsSanitizer._drop_stray_empty_tokens(
                    [a for a in docker_arguments if a is not None])
        else:
            switches = []
            if task_docker_arguments:
                switches = DockerArgsSanitizer.get_list_of_switches(task_docker_arguments)
                switches = list(set(switches) & set(override_switches))
                base_cmd += DockerArgsSanitizer._drop_stray_empty_tokens(
                    [a for a in task_docker_arguments if a is not None])
            if extra_docker_arguments:
                extra_docker_arguments = DockerArgsSanitizer.filter_switches(extra_docker_arguments, switches)
                base_cmd += DockerArgsSanitizer._drop_stray_empty_tokens(
                    [a for a in extra_docker_arguments if a is not None])
        return base_cmd, stripped_switches

    @staticmethod
    def resolve_port_mapping(config, docker_arguments: List[str]) -> Optional[tuple]:
        """
        If we have port mappings in the docker cmd, this function will do two things
        1. It will add an environment variable (CLEARML_AGENT_HOST_IP) with the host machines IP address
        2. it will return a runtime property ("_external_host_tcp_port_mapping") on the Task with the port mapping merged
        :param config:
        :param docker_arguments:
        :return: new docker commands with additional one to add docker
        (i.e. changing the ports if needed and adding the new env var), runtime property
        """
        if not docker_arguments:
            return None
        # make a copy we are going to change it
        docker_arguments = docker_arguments[:]
        port_mapping_filtered = [
            p for p in DockerArgsSanitizer.filter_switches(docker_arguments, include_switches=["p", "publish"])
            if p and p.strip()
        ]

        if not port_mapping_filtered:
            return None

        # test if network=host was requested, docker will ignore published ports anyhow, so no use in parsing them
        network_filtered = DockerArgsSanitizer.filter_switches(
            docker_arguments, include_switches=["network", "net"])
        network_filtered = [t for t in network_filtered if t.strip == "host" or "host" in t.split("=")]
        # if any network is configured, we ignore it, there is nothing we can do
        if network_filtered:
            return None

        # verifying available ports, remapping if necessary
        port_checks = TcpPorts(allowed_ports_range=config.get('agent.docker_args_allowed_port_range', []))
        for i_p in range(len(port_mapping_filtered)):
            port_map = port_mapping_filtered[i_p]
            if not port_map.strip():
                continue
            # skip the flag
            if port_map.strip().startswith("-"):
                continue

            # todo: support udp?!
            # example: "8080:80/udp"
            if port_map.strip().split("/")[-1] == "udp":
                continue

            # either no type specified or tcp
            ports_host, ports_in = port_map.strip().split("/")[0].split(":")[-2:]
            # verify ports available
            port_range = int(ports_host.split("-")[0]), int(ports_host.split("-")[-1])+1
            if not all(port_checks.check_tcp_port_available(p) for p in range(port_range[0], port_range[1])):
                # we need to find a new range (this is a consecutive range)
                new_port_range = port_checks.find_port_range(port_range[1]-port_range[0])

                if not new_port_range:
                    # we could not find any, leave it as it?!
                    break

                # replace the ports,
                for i in range(len(docker_arguments)):
                    if docker_arguments[i].strip() != port_map.strip():
                        continue
                    slash_parts = port_map.strip().split("/")
                    colon_parts = slash_parts[0].split(":")
                    colon_parts[-2] = "{}-{}".format(new_port_range[0], new_port_range[-1]) \
                        if len(new_port_range) > 1 else str(new_port_range[0])

                    docker_arguments[i] = "/".join(slash_parts[1:] + [":".join(colon_parts)])
                    port_mapping_filtered[i_p] = docker_arguments[i]
                    break

        additional_cmd = []
        if not DockerArgsSanitizer._machine_ip:
            DockerArgsSanitizer._machine_ip = ENV_FORCE_HOST_MACHINE_IP.get() or get_private_ip(config)

        if DockerArgsSanitizer._machine_ip:
            additional_cmd += ["-e", "CLEARML_AGENT_HOST_IP={}".format(DockerArgsSanitizer._machine_ip)]

        # sanitize, remove ip/type
        ports = ",".join([":".join(t.strip().split("/")[0].split(":")[-2:])
                          for t in port_mapping_filtered if t.strip() and not t.strip().startswith("-")])

        # update Tasks runtime
        additional_task_runtime = {"_external_host_tcp_port_mapping": ports}

        return docker_arguments+additional_cmd, additional_task_runtime


class DockerArgsTemplateResolver(TemplateResolver):
    def resolve_from_docker_cmd(self, full_docker_cmd):
        if not full_docker_cmd or not self.task_session.check_min_api_version("2.20"):
            return full_docker_cmd

        # convert docker template arguments (i.e. ${CLEARML_} ) based on the current Task
        for i, token in enumerate(full_docker_cmd[:-1]):
            # skip the ones which are obviously not our prefix
            if CustomTemplate.delimiter not in token or CustomTemplate.prefix not in token:
                continue

            queue_id = self.queue_id or self.task_info.get("execution", {}).get("queue")
            queue_name = CustomTemplate.get_queue_name(self.task_session, queue_id)

            tmpl = CustomTemplate(token)
            # replace it
            try:
                full_docker_cmd[i] = tmpl.default_custom_substitute(
                    queue_id=queue_id,
                    queue_name=queue_name,
                    worker_id=self.worker_id,
                    task_info=self.task_info,
                    provider_info=self.provider_info,
                    config=self.task_session.config,
                    user_vaults=self.user_vaults,
                    user_info=self.user_info,
                    project_info=self.project_info,
                )
            except Exception as ex:
                print("Failed parsing ClearML Template argument [{}] skipped: error ()".format(token, ex))

        return full_docker_cmd
