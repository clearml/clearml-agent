import base64
import re
import shlex
from typing import Any, Tuple, List, TYPE_CHECKING, Optional, Iterable, Mapping, Union
from urllib.parse import urlunparse, urlparse, quote

from clearml_agent.definitions import (
    ENV_AGENT_GIT_PASS,
    ENV_AGENT_SECRET_KEY,
    ENV_AWS_SECRET_KEY,
    ENV_AZURE_ACCOUNT_KEY,
    ENV_AGENT_AUTH_TOKEN,
    ENV_DOCKER_IMAGE,
    ENV_DOCKER_ARGS_HIDE_ENV,
    ENV_DOCKER_ARGS_DONT_HIDE_ENV,
    ENV_HIDE_ALL_VALUES,
    ENV_HIDE_SECRETS_EXTRA_PATTERNS,
    ENV_FORCE_HOST_MACHINE_IP,
)
from clearml_agent.helper.environment.converters import strtobool
from clearml_agent.helper.sdk_client.utilities.networking import get_private_ip
from clearml_agent.helper.os.networking import TcpPorts
from clearml_agent.helper.custom_template import CustomTemplate, TemplateResolver

if TYPE_CHECKING:
    from clearml_agent.session import Session


# Env var names that look like credentials (e.g. ANTHROPIC_API_KEY, HF_TOKEN, DB_PASSWORD, DB_PWD, GITHUB_PAT).
# Vault `environment` sections and extra_docker_arguments carry arbitrary user secrets whose names are not known
# in advance. AUTHOR (GIT_AUTHOR_NAME) is not a credential, AUTHORIZATION is.
_SECRET_WORD = r"(?:key|secret|token|pass|pwd|auth(?!or(?!i[sz]))|credential|(?<![a-z])pat(?![a-z]))"


def _secret_name(chars):
    """
    A run of `chars` that contains a secret word. The word is looked up once and the run is then matched whole:
    `[chars]*word[chars]*` rescans the rest of a long run for every secret word in it, which takes minutes on a
    long setup script (any task can set one)
    """
    return r"(?=[{0}]*?{1})[{0}]+".format(chars, _SECRET_WORD)


_SECRET_NAME = _secret_name("A-Za-z0-9_")
_SECRET_ENV_NAME_RE = re.compile(r"(?i)^{}$".format(_SECRET_NAME))

# Parts of a name that make it a credential's name for masking task output (is_credential_name): a part that ends with
# a credential word (PGPASSWORD, DBPASS, ADMINPWD, SSHKEY, HFTOKEN) or with the plural of key or password (API_KEYS),
# and the words of _CREDENTIAL_NAME_PARTS as a whole part. Plural tokens are model settings (MAX_TOKENS, STOP_TOKENS,
# SPECIAL_TOKENS hold `<|endoftext|>`)
_CREDENTIAL_NAME_ENDING_RE = re.compile(r"(?:pass(?:word|wd|phrase)?|pwd|key|secret|token)$|(?:key|password)s$")
_CREDENTIAL_NAME_PARTS = frozenset(("auth", "authorization", "cred", "creds", "credential", "credentials", "pat",
                                    "passcode"))
# parts that end with a credential word and are not one
_NOT_CREDENTIAL_NAME_PARTS = frozenset(("bypass", "compass", "multipass", "lowpass", "highpass", "bandpass", "oldpwd",
                                        "monkey", "hotkey", "hotkeys", "turkey", "routingkey", "routingkeys"))
# a last part that tells where or what kind a credential is, not the credential (SSH_KEY_PATH, TOKEN_URL, KEY_NAME,
# TOKEN_TYPE); ID is not one of them: aws_access_key_id is a credential
_METADATA_NAME_ENDINGS = frozenset(("dir", "path", "file", "folder", "url", "endpoint", "type", "name"))
# a part that makes a name a public key's (PUB_KEY, PUBKEY, PUBLIC_KEY, publicKey)
_PUBLIC_NAME_PART_RE = re.compile(r"pub(?:lic)?(?:keys?)?$")
_NAME_PART_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def is_credential_name(name):
    # type: (str) -> bool
    """
    Whether `name` is a credential's name by a strict rule, for masking task output by value: a part of it is a
    credential word or ends with one, the parts split on any other character, camelCase and digits, and its last part
    is not one of _METADATA_NAME_ENDINGS and no part is a public one. HF_TOKEN, aws_access_key_id, npmAuthToken,
    GITHUB_PAT, PGPASSWORD, DBPASS and API_KEYS are; TOKENIZER_NAME, KEYCLOAK_REALM, keyserver, PASSPORT_ID,
    PROXY_BYPASS, MAX_TOKENS, SSH_KEY_PATH and PUBLIC_KEY are not (the printouts mask those too: a false positive costs
    less there)
    """
    parts = [part.lower() for part in _NAME_PART_RE.findall(name)]
    if not parts or parts[-1] in _METADATA_NAME_ENDINGS or any(_PUBLIC_NAME_PART_RE.match(part) for part in parts):
        return False
    return any(
        part in _CREDENTIAL_NAME_PARTS or (
            part not in _NOT_CREDENTIAL_NAME_PARTS and _CREDENTIAL_NAME_ENDING_RE.search(part) is not None)
        for part in parts
    )


# One shell word: quoted (a quoted value may span lines), $'...', a $(...) or `...` substitution, or a bare run up to
# a separator, a printf `\n` or `\t`, continued past any other `\` (an escaped character or a line continuation).
# A substitution ends at the next `(` too, so an unclosed one is not scanned to the end of the line again for every
# name before it.
_SHELL_VALUE = (
    r"(?:'[^']*'|\"(?:[^\"\\]|\\[\s\S])*\"|\$'(?:[^'\\]|\\[\s\S])*'|\$\([^()\n]*\)|`[^`\n]*`"
    r"|(?:[^\s\"',;\]|&<>\\`]|\\[^nt\n]|\\\n)+)"
)
# The value of a `NAME = VALUE` line of a file (~/.aws/credentials, TOML, INI, YAML `NAME: VALUE`): a quoted value,
# or the rest of the line up to the quote that ends the shell string around it (`echo 'password = a b;c' >> f`),
# a printf `\n`, or a ` ; `, ` && `, ` || ` or ` | ` between commands (the rest of a one-line script)
_COMMAND_SEPARATOR = r"(?:;|&&|\|\|?)(?!\S)"
_LINE_BARE_VALUE = r"(?![ \t]|{0})(?:(?![ \t]{0})(?:[^\n'\"\\]|\\[^nt\n]))+".format(_COMMAND_SEPARATOR)
_LINE_VALUE = r"(?:'[^'\n]*'|\"(?:[^\"\\\n]|\\.)*\"|" + _LINE_BARE_VALUE + ")"
# Spaces between a flag and its value, including a `\` line continuation
_SHELL_SPACE = r"(?:[ \t]|\\\n)+"
# NAME=VALUE in a shell command
_SECRET_ASSIGNMENT_RE = re.compile(r"(?i)\b(?P<name>{})\\?=(?P<value>{})".format(_SECRET_NAME, _SHELL_VALUE))
# NAME = VALUE with spaces or tabs on either side of the `=`, as in a file (`aws_secret_access_key = X` in
# ~/.aws/credentials, TOML, INI). `[ $TOKEN = skip ]` compares a variable, it does not set one
_SECRET_SPACED_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<!\$)\b(?P<name>{})(?:[ \t]+\\?=|\\?=(?=[ \t]))[ \t]*(?P<value>{})".format(_SECRET_NAME, _LINE_VALUE)
)
# `--password X`, `--token=X`, `--api-key X`. `--password-stdin` takes no value. Flags that only look like
# credentials (`--keyserver`) are masked too: in a printout a false positive costs less than a leak.
_SECRET_FLAG_RE = re.compile(r"(?i)(?<!\S)--(?P<name>{})(?<!-stdin)(?:{}|=)(?!-)(?P<value>{})".format(
    _secret_name("A-Za-z0-9_-"), _SHELL_SPACE, _SHELL_VALUE
))
# Options of a command, one after the other: `--name`, `--name=value` or `--name value`. A value never starts with
# `-` and is never the word `set`, so each run of words has one reading (no backtracking through the ways to split it).
# At most 8 of them: a run can hold the next `config` or `poetry config` (as a value, or in `--config`), and from each
# of them in a line of `config --a config --a ...` it would be read again to the end of the line
_OPTION = r"[ \t]+(?:--?[A-Za-z][\w-]*(?:=\S*|[ \t]+(?!set(?!\S))[^\s-]\S*)?|--)"
_OPTIONS = r"(?:{}){{0,8}}".format(_OPTION)
# `aws configure set aws_secret_access_key X` (or `default.aws_secret_access_key`, `--profile p` before or after),
# `npm config set //registry.npmjs.org/:_authToken X`: a setting whose name looks like a credential
_CONFIG_SET_RE = re.compile(r"(?i)\bconfig(?:ure)?{}[ \t]+set[ \t]+(?P<name>{}){}(?P<value>{})".format(
    _OPTIONS, _secret_name("A-Za-z0-9_.:/@-"), _SHELL_SPACE, _SHELL_VALUE
))
# `poetry config http-basic.<repo> <user> X` (the user is shown), `poetry config pypi-token.<repo> X`
_POETRY_CREDENTIALS_RE = re.compile(
    r"\bpoetry[ \t]+config{0}[ \t]+(?:http-basic\.\S+[ \t]+{1}|pypi-token\.\S+)[ \t]+(?P<value>{1})".format(
        _OPTIONS, _SHELL_VALUE
    )
)
# `wandb login KEY`, also after options (`--relogin`, `--cloud`, `--host URL`). --host and --base-url are the only
# options that take a value, so each run of options has one reading. A key has a digit (W&B keys are hex or longer
# random strings): prose such as `echo run wandb login first` is left alone
_WANDB_LOGIN_RE = re.compile(
    r"\bwandb{0}login(?:{0}(?:--(?:host|base-url)(?:=|{0})\S+|--?(?!(?:host|base-url)(?![\w-]))[A-Za-z][\w-]*))*"
    r"{0}(?!-)(?=\S*\d)(?P<value>{1})".format(_SHELL_SPACE, _SHELL_VALUE)
)
# netrc `password X`: after `machine host` or `default` (with its login, account or port) on the same line, or
# starting a line (a here-document) or following a `\n` (and `\t`) in printf text. Prose (`echo Enter password for
# user`) is neither. An entry starts after a space, a line break, a quote or a printf `\n`, so each entry of
# `printf 'machine a login u password X\nmachine b login v password Y\n'` is one. A login, account or port is never a
# word that starts an entry: `default` has no host, so in `default login default login ...` each `default` would also
# be the login before it, and the search from each entry would run through all the entries after it.
_NETRC_ENTRY_START = r"(?:(?<![^\s'\"])|(?<=\\n))(?=machine[ \t]+\S|default[ \t]+(?:login|account)[ \t])"
_NETRC_PASSWORD_RE = re.compile(
    r"(?m)(?:" + _NETRC_ENTRY_START + r"(?:machine[ \t]+\S+|default)"
    r"(?:[ \t]+(?:login|account|port)[ \t]+(?!\S*?" + _NETRC_ENTRY_START + r")\S+)*[ \t]+"
    r"|(?:^|(?<=\\n))(?:[ \t]|\\t)*)"
    r"password(?:[ \t]|\\t)+(?![=:])(?P<value>'[^'\n]*'|\"[^\"\n]*\"|(?:[^\s\"',;\]|&<>\\]|\\(?![nt]))+)"
)
# A quoted value of a key that looks like a credential: JSON `{"password": "X"}` (also `\"`-escaped in a shell
# string, and with `\"` inside the value), a Python dict `'password': 'X'`, YAML `password: "X"`. The quotes stay
# around the masked value.
_SECRET_QUOTED_FIELD_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])(?P<q1>(?:\\?[\"'])?)(?P<name>{})(?P=q1)[ \t]*:[ \t]*(?P<q2>\\?[\"'])"
    r"(?P<value>(?:(?!(?P=q2))(?:\\.|[^\n\\]))*)(?P=q2)".format(_secret_name("A-Za-z0-9_-"))
)
# `docker login -u user -p X` (podman, helm registry, oras...); outside a login command `-p` is usually a port.
# The search for `-p` stops at the next login, so a line of logins is not scanned to its end from each of them.
_LOGIN_WORD = r"(?<!\S)login(?!\S)"
_LOGIN_SHORT_PASSWORD_RE = re.compile(r"{0}(?:(?!{0})(?:[^\n;|&]|\\\n))*?\s-p(?:{1}|=)?(?P<value>{2})".format(
    _LOGIN_WORD, _SHELL_SPACE, _SHELL_VALUE
))
# `curl -u user:password`
_USER_PASSWORD_RE = re.compile(r"(?<!\S)(?:-u|--user){}[^\s:'\"]+:(?!//)(?P<value>[^\s'\"]+)".format(_SHELL_SPACE))
# `echo X | docker login --password-stdin`, also with the pipe continued on the next line (a `\` before or after
# the `|`): the password is whatever is echoed into the pipe. The search stops at the next echo or printf, so a line
# of them is not scanned to its end from each of them.
_ECHO_WORD = r"\b(?:echo|printf)\b"
_PASSWORD_STDIN_RE = re.compile(
    r"{0}(?P<value>(?:(?!{0})(?:[^|\n;&\\]|\\[\s\S]))*)\|(?:(?!{0})(?:[^\n;&\\]|\\[\s\S]))*?--password-stdin".format(
        _ECHO_WORD
    )
)
# `... --password-stdin <<< X`, `gh auth login --with-token <<< X`
_HERE_STRING_RE = re.compile(r"<<<\s*(?P<value>{})".format(_SHELL_VALUE))
# `Authorization: Bearer X`, `PRIVATE-TOKEN: X`, `X-Api-Key: X` headers, and YAML `password: X` (the value runs to the
# end of the line, see _LINE_VALUE; a quoted value is _SECRET_QUOTED_FIELD_RE's). A name only starts where a run of
# name characters starts: starting again after every `-` of a long run would rescan the rest of the run each time.
_SECRET_HEADER_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9-])(?P<name>authorization|{}):[ \t]+(?:(?:bearer|basic|token)[ \t]+)?(?P<value>{})".format(
        _secret_name("A-Za-z0-9-"), _LINE_BARE_VALUE
    )
)
# `X-Api-Key:X`, `PRIVATE-TOKEN:X`: a header without a space after the colon (curl -H 'X-Api-Key:X'). The name has a
# `-`, as header names do, and is not in a URL, so `key:value` text and `https://user:password@host` are left alone.
_SECRET_DASHED_HEADER_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9/-])(?=[A-Za-z0-9]*-)(?P<name>{}):(?!//)(?P<value>[^\s'\"]+)".format(
        _secret_name("A-Za-z0-9-")
    )
)
# A PEM private key (OPENSSH, RSA, EC, ENCRYPTED, PKCS#8, a PGP PRIVATE KEY BLOCK) on lines of its own or with printf
# `\n` between them: the body is masked, the BEGIN and END lines are shown. Public keys and certificates are not
# matched. The body never holds `-----`, so the search from a BEGIN line without an END line stops at the next one.
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?P<label>[A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?)-----(?:\\n|\r?\n)"
    r"(?P<value>(?:(?!-----)[\s\S])+?)(?:\\n|\r?\n)[ \t]*-----END (?P=label)-----"
)
_PRIVATE_KEY_LINE_BREAK_RE = re.compile(r"\\n|\r?\n")
# Any assignment, flag or header: the name (group "name") is then checked against agent.hide_secrets_extra_patterns.
# The name is the whole word before the separator (`sentry.dsn`, `customer-id`, `-eSENTRY_DSN`), so a broad pattern
# (`.+`) can not stretch it over other text, and a match only starts where a word starts, so each scan is linear.
# `==` and `+=` are separators too (`SECRET==x`, `SECRET+=x`), except `==` before a digit, so `pkg==1.0` stays readable.
_ASSIGNMENT_NAME = r"(?<![A-Za-z0-9_.-])(?:-[A-Za-z0-9_])?[A-Za-z0-9_][A-Za-z0-9_.-]*"
_ASSIGNMENT_SEPARATOR = r"(\\?\+?=(?:=(?!\d))?)(?!=\d)"
_ANY_ASSIGNMENT_RE = re.compile(r"(?P<name>{}){}{}".format(_ASSIGNMENT_NAME, _ASSIGNMENT_SEPARATOR, _SHELL_VALUE))
# The file-line forms of any name, whose value runs to the end of the line, the quote that ends the shell string
# around it or a ` ; `, ` && `, ` || ` or ` | ` between commands, as for the built-in names (_LINE_VALUE): NAME = VALUE
# with spaces or tabs on either side of the separator (group "equals"; `pkg == 1.0` stays readable) and a
# `NAME: VALUE` header or YAML line (after `Bearer`, `Basic` or `Token`; a quoted YAML value is _ANY_QUOTED_FIELD_RE's).
# `$NAME = x` compares a variable (`[ $mode = fast ]`), and `<hidden: agent.NAME>` is the placeholder of a hidden docker
# script. See _mask_line_values
_SPACED_EQUALS = r"\\?\+?=(?:=(?![ \t]*\d))?"
_ANY_LINE_NAME_RE = re.compile(
    r"(?i)(?<![$<])(?P<name>{0})(?:(?P<equals>[ \t]+{1}[ \t]*|{1}[ \t]+)(?!=[ \t]*\d)"
    r"|:[ \t]+(?:(?:bearer|basic|token)[ \t]+)?)".format(_ASSIGNMENT_NAME, _SPACED_EQUALS)
)
_LINE_VALUE_RE = re.compile(_LINE_VALUE)
_LINE_BARE_VALUE_RE = re.compile(_LINE_BARE_VALUE)
# `--name value` and `--name=value`, also inside a quoted string (`ARGS='--customer-id=x'`, `"--dsn=x"`)
_ANY_FLAG_RE = re.compile(r"((?<![^\s'\"])--(?P<name>[A-Za-z0-9_.-]+)(?<!-stdin)(?:{}|=))(?!-){}".format(
    _SHELL_SPACE, _SHELL_VALUE
))
# `X-Sentry-Dsn:x`: a header of any name without a space after the colon (see _SECRET_DASHED_HEADER_RE). With
# agent.hide_all_values only where it starts a quoted string (`-H 'X-Customer:x'`): an image tag (`my-image:1.0`, a
# docker command word of its own) has the same form
_ANY_DASHED_HEADER_RE = re.compile(
    r"(?<![A-Za-z0-9/-])(?=[A-Za-z0-9]*-)(?P<name>[A-Za-z0-9-]+):(?!//)(?P<value>[^\s'\"]+)"
)
# An option attached to the name: `-eNAME=` and `-dteNAME=` (docker), `-DNAME=` (java), `-PNAME=` (gradle). A name is
# read both ways, so gradle's `-Pemail=x` is named email and docker's `-PeNAME=x` NAME
_ATTACHED_OPTION_RES = (re.compile(r"^-[dtiPq]*e"), re.compile(r"^-[A-Za-z]"))
# With agent.hide_all_values: every NAME=VALUE, including `-eNAME=VALUE`, `-DNAME=VALUE` and the last part of a
# dotted name (`--sentry.dsn=x`), but not `pkg==1.0` and not a single-dash option (`-v=/a:/b`). A docker env option
# glued to its NAME=VALUE (`-ite=NAME=VALUE`) is not a name: the NAME after it is
_HIDE_ALL_ASSIGNMENT_RE = re.compile(
    r"((?<![A-Za-z0-9_-])(?!-[dtiPq]+e=[A-Za-z_][A-Za-z0-9_]*=)(?:-[A-Za-z0-9_])?[A-Za-z0-9_][A-Za-z0-9_-]*)"
    r"{}{}".format(_ASSIGNMENT_SEPARATOR, _SHELL_VALUE)
)
# and every `--name=value`, also inside a quoted string. `--name value` stays shown: whether an option takes a value is
# not known, and the next word can be the image or a positional argument. A value that is a NAME=VALUE
# (`--env=NAME=x`) is _HIDE_ALL_ASSIGNMENT_RE's, which keeps its name
_HIDE_ALL_FLAG_RE = re.compile(r"((?<![^\s'\"])--[A-Za-z0-9_][A-Za-z0-9_.-]*=)(?![^\s'\"=]*=){}".format(_SHELL_VALUE))
# A quoted JSON / YAML / dict value (`{"dsn": "x"}`, `{\"dsn\": \"x\"}`, `{'dsn': 'x'}`, `dsn: "x"`, with an escaped
# quote inside the value as for the built-in names) and a `config set` / `configure set` setting of any name (group
# "name"), also after options: masked if the name matches agent.hide_secrets_extra_patterns, or with
# agent.hide_all_values. A match only starts where a word starts, and a quoted value ends at its line.
_ANY_QUOTED_FIELD_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])((?:\\?[\"'])?)(?P<name>[A-Za-z0-9_][A-Za-z0-9_.-]*)\1[ \t]*:[ \t]*(\\?[\"'])"
    r"(?P<value>(?:(?!\3)(?:\\.|[^\n\\]))*)\3"
)
# At most 8 options before `set`: a run of options can hold the next `config` word (as a value, or in `--config`), and
# from each of them in a line of `config --a config --a ...` it would be read again to the end of the line
_ANY_CONFIG_SET_RE = re.compile(
    r"\bconfig(?:ure)?(?:{}){{0,8}}[ \t]+set[ \t]+(?P<name>[A-Za-z0-9_.:/@-]+){}(?P<value>{})".format(
        _OPTION, _SHELL_SPACE, _SHELL_VALUE
    )
)

# Set by configure_secret_masking(): at import time (environment variables only), by every Session() with its
# configuration, and again after the vaults are applied and on a configuration reload
_extra_secret_name_res = []  # type: List[re.Pattern]
_hide_all_values = False
_warned = set()


def _warn_once(message):
    if message not in _warned:
        _warned.add(message)
        print("WARNING: {}".format(message))


def _as_bool(value, what):
    if value is None or isinstance(value, bool):
        return bool(value)
    text = str(value).strip()
    if not text:
        return False
    try:
        return bool(strtobool(val=text))
    except ValueError:
        # a security switch: a typo turns masking on rather than silently leaving it off
        _warn_once(message="invalid {} value {!r}, treating it as true".format(what, value))
        return True


def _compile_extra_patterns(patterns):
    """ :return: the compiled patterns, and whether any pattern is invalid or matches an empty name """
    compiled, invalid = [], False
    for pattern in patterns:
        try:
            regex = re.compile(pattern, re.IGNORECASE)
            if regex.search(""):
                raise re.error("it matches an empty name")
        # not only re.error: `a{4294967296}` raises OverflowError, deeply nested groups RecursionError
        except Exception as ex:
            _warn_once(message="ignoring secret masking pattern {!r}: {}, masking every value instead".format(
                pattern, ex
            ))
            invalid = True
            continue
        compiled.append(regex)
    return compiled, invalid


def configure_secret_masking(extra_patterns=None, hide_all=False, layers=None):
    # type: (Optional[Iterable[str]], Any, Optional[Iterable[Tuple[Any, Any]]]) -> None
    """
    Set the extra name patterns whose values are masked, on top of the built-in ones, and whether to mask every value
    regardless of its name. A pattern is a regular expression searched (case-insensitive) in the name.
    CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS (whitespace-separated) adds more patterns and
    CLEARML_AGENT_HIDE_ALL_VALUES turns hide_all on. An invalid pattern turns hide_all on too: a typo masks every
    value rather than leaving the values it was meant to mask in clear.

    :param layers: (extra_patterns, hide_all) settings of several configuration layers to add up instead (see
        Session.apply_secret_masking_config): every layer's patterns are used, and any layer turns hide_all on
    """
    global _extra_secret_name_res, _hide_all_values
    invalid = False
    patterns, hide_all_values = [], []
    for layer_patterns, layer_hide_all in [(extra_patterns, hide_all)] if layers is None else layers:
        hide_all_values.append(layer_hide_all)
        if isinstance(layer_patterns, str):
            layer_patterns = layer_patterns.split()
        elif layer_patterns is not None and not isinstance(layer_patterns, (list, tuple)):
            _warn_once(message="ignoring agent.hide_secrets_extra_patterns {!r}: expected a list of strings, masking "
                               "every value instead".format(layer_patterns))
            layer_patterns, invalid = None, True
        for pattern in layer_patterns or []:
            if not isinstance(pattern, str):
                _warn_once(message="ignoring secret masking pattern {!r}: not a string, masking every value "
                                   "instead".format(pattern))
                invalid = True
            elif pattern not in patterns:
                patterns.append(pattern)
    patterns += [p for p in (ENV_HIDE_SECRETS_EXTRA_PATTERNS.get() or "").split() if p not in patterns]
    _extra_secret_name_res, invalid_pattern = _compile_extra_patterns(patterns=patterns)
    _hide_all_values = (
        invalid
        or invalid_pattern
        or any(_as_bool(value=value, what="agent.hide_all_values") for value in hide_all_values)
        or _as_bool(value=ENV_HIDE_ALL_VALUES.get(), what=ENV_HIDE_ALL_VALUES.vars[0])
    )


def secret_masking_settings():
    # type: () -> Tuple[List[re.Pattern], bool]
    """ :return: the compiled extra name patterns and the hide_all flag in effect """
    return list(_extra_secret_name_res), _hide_all_values


def secret_masking_env():
    # type: () -> dict
    """
    Environment variables passing the masking settings in effect (configuration, vaults and environment) to the agent
    running a task (docker container or venv subprocess). That agent adds them to the settings of its own
    configuration, so a list or a false hide_all_values in the task owner's vault does not drop them.
    """
    patterns = []
    for regex in _extra_secret_name_res:
        if regex.pattern.split() == [regex.pattern]:
            patterns.append(regex.pattern)
        else:
            _warn_once(message="secret masking pattern {!r} contains whitespace and is not passed in {}".format(
                regex.pattern, ENV_HIDE_SECRETS_EXTRA_PATTERNS.vars[0]
            ))
    env = {}
    if patterns:
        env[ENV_HIDE_SECRETS_EXTRA_PATTERNS.vars[0]] = " ".join(patterns)
    if _hide_all_values:
        env[ENV_HIDE_ALL_VALUES.vars[0]] = "1"
    return env


def secret_masking_config():
    # type: () -> dict
    """
    The masking settings in effect (configuration file, vaults, environment) that are on, as configuration values,
    for the configuration of an agent that runs a task (a container, a k8s pod, a Slurm/PBS job): its own environment
    and vaults come from the task and only add to the settings of its configuration file
    """
    config = {}
    if _extra_secret_name_res:
        config["agent.hide_secrets_extra_patterns"] = [regex.pattern for regex in _extra_secret_name_res]
    if _hide_all_values:
        config["agent.hide_all_values"] = True
    return config


def is_secret_name(name):
    # type: (Any) -> bool
    """
    :return: True if the value of an environment variable with this name must be masked: a built-in secret name,
        a name matching agent.hide_secrets_extra_patterns, or any name at all when agent.hide_all_values is on
    """
    # a name read from configuration or a pod spec may be a number
    name = str(name) if name else ""
    return (
        _hide_all_values
        or bool(_SECRET_ENV_NAME_RE.match(name))
        or is_extra_secret_name(name=name)
    )


def is_extra_secret_name(name):
    # type: (str) -> bool
    """Whether `name` matches an agent.hide_secrets_extra_patterns pattern, a credential name the admin defined"""
    # an attached option is not part of the name (`-eDSN` is DSN, `-Dsentry.dsn` is sentry.dsn), and names are spelled
    # with dashes and dots (`--customer-id`, `Customer-Id:`, `sentry.dsn`) where patterns usually have underscores
    names = {name.lstrip("-")} | {regex.sub("", name) for regex in _ATTACHED_OPTION_RES}
    names.update([n.replace(".", "_").replace("-", "_") for n in names])
    return any(regex.search(n) for regex in _extra_secret_name_res for n in names)


# Real configuration nests a few names in one value (`JAVA_OPTS=-Dsentry.dsn=x`). Deeper nesting (`a=a=a=...` in text
# a task controls) masks the rest of the value whole instead of recursing further.
_MAX_NESTED_NAMES = 8


def _mask_if_extra_secret(match, prefix, depth, found=None):
    """
    :param prefix: the matched text up to the value
    :param depth: how many names this value is nested in
    :param found: if given, a value masked for its name is added to it (see sanitize_secrets_in_text)
    :return: the match with its value masked if the name matches an extra pattern, otherwise with the extra
        patterns applied inside the value (`--env=SENTRY_DSN=x`, `JAVA_OPTS=-Dsentry.dsn=x`)
    """
    value = match.group(0)[len(prefix):]
    if is_extra_secret_name(name=match.group("name")):
        # a flag in an assignment's quoted value (`ARGS='--dsn=x'`) is masked inside the value, then seen again
        if found is not None and value != MASKED_CREDENTIAL:
            found.add((match.group("name"), _secret_value(text=value)))
        return prefix + "********"
    if depth >= _MAX_NESTED_NAMES:
        return prefix + "********"
    return prefix + _mask_extra_secrets(s=value, depth=depth + 1, found=found)


def _mask_extra_secrets(s, depth=0, found=None):
    s = _ANY_ASSIGNMENT_RE.sub(
        lambda m: _mask_if_extra_secret(match=m, prefix=m.group("name") + m.group(2), depth=depth, found=found), s
    )
    return _ANY_FLAG_RE.sub(
        lambda m: _mask_if_extra_secret(match=m, prefix=m.group(1), depth=depth, found=found), s)


def _mask_line_values(s, hide_all, found=None):
    """
    Masks the value of each file-line form (_ANY_LINE_NAME_RE) whose name matches an extra pattern (reported in
    `found` with its name), and with hide_all the value of every one (prose such as `Note: ...` included). The value
    can hold other names: those are skipped. The names are found in one scan and only the masked values are read, so a
    line of names that are not masked (`a = a = ...`) is not read again from each of them
    """
    result, end = [], 0
    for match in _ANY_LINE_NAME_RE.finditer(s):
        if match.start() < end:
            continue
        equals = match.group("equals") is not None
        extra = is_extra_secret_name(name=match.group("name"))
        value = (extra or hide_all) and (_LINE_VALUE_RE if equals else _LINE_BARE_VALUE_RE).match(s, match.end())
        if not value:
            continue
        if extra and found is not None:
            found.add((match.group("name"), _secret_value(text=value.group())))
        result.append(s[end:match.end()] + MASKED_CREDENTIAL)
        end = value.end()
    return "".join(result) + s[end:]


def _mask_named_value(match, hide_all, found=None):
    """
    :return: a _ANY_QUOTED_FIELD_RE, _ANY_CONFIG_SET_RE or _ANY_DASHED_HEADER_RE match with its value masked if its
        name matches an extra pattern (the value is then added to `found`) or if hide_all, otherwise as is
    """
    if is_extra_secret_name(name=match.group("name")):
        return _masker(found=found)(match)
    return _masker()(match) if hide_all else match.group(0)


def _mask_quoted_fields(s, hide_all, depth=0, found=None):
    """
    The _ANY_QUOTED_FIELD_RE values of `s` masked as _mask_named_value does. The value of a field that is not masked
    can hold fields of its own (JSON in a JSON string, with escaped quotes), masked the same way up to
    _MAX_NESTED_NAMES deep; deeper, the value is masked whole
    """
    def replace(match):
        if hide_all or depth >= _MAX_NESTED_NAMES or is_extra_secret_name(name=match.group("name")):
            return _mask_named_value(match=match, hide_all=True, found=found)
        start, end = match.start("value") - match.start(), match.end("value") - match.start()
        value = _mask_quoted_fields(s=match.group("value"), hide_all=hide_all, depth=depth + 1, found=found)
        return match.group(0)[:start] + value + match.group(0)[end:]
    return _ANY_QUOTED_FIELD_RE.sub(replace, s)


configure_secret_masking()


MASKED_CREDENTIAL = "********"

# A docker env option attached to its NAME=value: `--env=NAME=value`, `-eNAME=value` or `-e=NAME=value`, and
# `-dteNAME=value` or `-dte=NAME=value` (`-e` after other short options). A docker argument list item holding one is one
# word, and the name of a NAME=value assignment in text starts after its `-`
_ATTACHED_ENV_OPTION_RE = re.compile(r"(?<![A-Za-z0-9_.-])(?:--env=|-[dtiPq]*e=?(?=[^-\s]))")
# A docker env option whose NAME=value is the next argument list item: `-e`, `--env`, and `-ite` (`-e` after other
# short options that take no value)
_ENV_OPTION_RE = re.compile(r"--env|-[dtiPq]*e")

# The agent admin's docker setup scripts. They are printed in every task's log (the configuration printout, the
# docker command), and a credential in them can take a form the masking does not recognize, so the printouts leave
# them out unless agent.hide_docker_scripts is false.
DOCKER_SCRIPT_KEYS = (
    "agent.extra_docker_shell_script", "agent.docker_init_bash_script", "agent.docker_preprocess_bash_script",
)

# matches the "user:password@" or "user@" part of a URL such as "https://user:password@host/repo.git"
# the user may be empty ("https://:token@host/repo.git"), and the password is everything up to the last "@"
# before the path, so a password containing an unquoted "@" does not get partially printed.
# A scheme is at most 63 characters: in a long run of scheme characters (`a-a-a-...`) every word boundary could
# start one, and an unbounded scheme would be rescanned to the end of the run from each of them
_URL_SCHEME = r"\b[a-zA-Z][a-zA-Z0-9+.-]{0,62}://"
_URL_CREDENTIALS_RE = re.compile(
    r"(?P<scheme>" + _URL_SCHEME + r")(?P<user>[^/@\s:'\"]*)(?::(?P<password>[^/\s'\"]*))?@"
)
# a token in the path of a conda channel URL: https://conda.anaconda.org/t/<token>/<channel>
_URL_PATH_TOKEN_RE = re.compile(_URL_SCHEME + r"[^\s/'\"]+(?:/[^\s/'\"]+)*?/t/(?P<value>[^\s/'\"]+)")

# passwords that are not the secret, the access token is then passed as the user
# (e.g. "https://token@host/repo.git", "https://token:x-oauth-basic@host/repo.git")
_PLACEHOLDER_PASSWORDS = ("", "x-oauth-basic")

# matches the credentials of an authorization header, e.g. http.extraheader="Authorization: Bearer token"
_AUTHORIZATION_HEADER_RE = re.compile(
    r"(?P<prefix>\bAuthorization:\s*(?:Bearer|Basic)\s+)(?P<value>[^\s'\"]+)", re.IGNORECASE
)

# a shorter secret is not masked as a literal: it is replaced as a plain substring, so it would also hide
# unrelated output (a password of "1234" masks part of a commit id, "git" masks every git command).
# A password in a URL or in an authorization header is masked regardless of its length
MIN_LITERAL_SECRET_LENGTH = 8


def _mask_url_credentials(match, found=None):
    scheme, user, password = match.group("scheme", "user", "password")
    if (password or "").lower() in _PLACEHOLDER_PASSWORDS and scheme.lower().endswith(("http://", "https://")):
        # there is no real password, so the user might be an access token.
        # This is only done for http(s), the user of other URLs is not a secret (e.g. "ssh://git@host/repo.git")
        if user and found is not None:
            found.add((None, user))
        user = user and MASKED_CREDENTIAL
    if password:
        if found is not None:
            found.add((None, password))
        password = MASKED_CREDENTIAL
    return "{}{}{}@".format(scheme, user, "" if password is None else ":" + password)


_QUOTED_VALUE_RE = re.compile(r"(\\?[\"'])([\s\S]*)\1\Z")


def _secret_value(text):
    # type: (str) -> str
    """A masked value as the program reading it gets it: without line continuations, surrounding spaces and quotes"""
    value = text.replace("\\\n", "").strip()
    match = _QUOTED_VALUE_RE.match(value)
    return match.group(2) if match else value


def literal_secrets_re(secrets):
    # type: (Iterable[str]) -> Optional[re.Pattern]
    """
    One pattern for the literal secrets of mask_credentials: each secret of at least MIN_LITERAL_SECRET_LENGTH
    characters and its URL-quoted form, longest first so a secret containing another one is masked whole.
    None if there is nothing to mask
    """
    variants = {
        variant
        for secret in secrets if secret and len(secret) >= MIN_LITERAL_SECRET_LENGTH
        for variant in (secret, quote(secret, safe=""))
    }
    if not variants:
        return None
    return re.compile("|".join(re.escape(variant) for variant in sorted(variants, key=len, reverse=True)))


def _match_name(match):
    # type: (re.Match) -> Optional[str]
    """The "name" group of a match, without a docker env option attached to it (`-eNAME=value`, `-dteNAME=value`)"""
    name = match.groupdict().get("name")
    start = match.start("name") if name else 0
    option = _ATTACHED_ENV_OPTION_RE.match(match.string, start - 1) if start else None
    return name[option.end() - start:] if option else name


def _masker(found=None, masked=MASKED_CREDENTIAL):
    """
    A re.sub replacement that replaces the "value" group of the match with `masked`, and adds (name, value) to
    `found`: the name the value was given under (see _match_name), None for a value whose format alone tells it is a
    credential (a URL password, a login -p password, a netrc password...)
    """
    def replace(match):
        if found is not None:
            found.add((_match_name(match=match), _secret_value(text=match.group("value"))))
        return match.string[match.start():match.start("value")] + masked + match.string[match.end("value"):match.end()]
    return replace


def _mask_private_key(match, found=None):
    """The body of a _PRIVATE_KEY_RE match masked; each line of it is added to `found` (cat prints a key by line)"""
    if found is not None:
        found.update((None, line.strip()) for line in _PRIVATE_KEY_LINE_BREAK_RE.split(match.group("value")))
    return _masker()(match)


def mask_credentials(output, secrets=(), found=None):
    # type: (Optional[Union[str, bytes]], Iterable[str], Optional[set]) -> Optional[Union[str, bytes]]
    """
    Mask passwords embedded in URLs (any URL, not only a specific one), conda channel tokens (`/t/<token>/`) and
    authorization headers, as well as any literal secret of at least MIN_LITERAL_SECRET_LENGTH characters (and its
    URL-quoted form) appearing in `output`. Returns the same type (str or bytes) as given.
    The user of an http(s) URL without a password is masked as well, since it might be an access token.

    :param found: if given, (None, value) is added to it for each masked URL password, token and header credential
    """
    if not output:
        return output
    is_bytes = isinstance(output, (bytes, bytearray))
    text = output.decode("utf-8", errors="replace") if is_bytes else output
    text = _URL_CREDENTIALS_RE.sub(lambda match: _mask_url_credentials(match=match, found=found), text)
    text = _URL_PATH_TOKEN_RE.sub(_masker(found=found), text)
    text = _AUTHORIZATION_HEADER_RE.sub(_masker(found=found), text)
    literal_secrets = literal_secrets_re(secrets=secrets)
    if literal_secrets:
        text = literal_secrets.sub(MASKED_CREDENTIAL, text)
    return text.encode("utf-8") if is_bytes else text


def sanitize_secrets_in_text(s, secrets=(), dont_hide_keys=(), hide_all=None, found=None):
    # type: (str, Iterable[str], Iterable[str], Optional[bool], Optional[set]) -> str
    """
    Masks credentials in free text (bash scripts, embedded clearml.conf snippets) where the names are not known:
    NAME=VALUE (or NAME = VALUE) assignments, command line flags and `config set` / `configure set` settings whose
    name looks like a credential, quoted JSON / YAML / dict values of such keys, poetry http-basic passwords and pypi
    tokens, `wandb login` keys, netrc passwords, login passwords passed with -p, curl -u user:password, text piped into
    --password-stdin or passed as a here-string, credentials in URLs (see mask_credentials), credential headers and
    the bodies of PEM private keys.

    :param secrets: values to mask wherever they appear (see mask_credentials)
    :param dont_hide_keys: names whose NAME=VALUE assignments are not masked for their name
    :param hide_all: mask the value of every NAME=VALUE (or NAME = VALUE, NAME: VALUE) assignment, `--option=value`,
        quoted JSON / YAML / dict field and `config set` setting (default: agent.hide_all_values)
    :param found: if given, (name, value) is added to it for each value masked for its name (see _masker; the names
        agent.hide_secrets_extra_patterns matches included, not the values masked for hide_all only), so they can be
        masked by value where their format is not recognized (e.g. in the output of a script that writes them to a
        file and prints it)
    """
    hide_all = _hide_all_values if hide_all is None else hide_all
    if hide_all and found is not None:
        # hide_all masks whole values that can hold a value masked for its name (`JAVA_OPTS = -Dsentry.dsn=x`): those
        # are found as without it
        sanitize_secrets_in_text(s=s, secrets=secrets, dont_hide_keys=dont_hide_keys, hide_all=False, found=found)
    masker = _masker(found=found)
    assignment = (lambda m: m.group(0) if _match_name(match=m) in dont_hide_keys else masker(m))
    # literal secrets first: the patterns below could mask the first word of one and leave the rest
    s = mask_credentials(s, secrets=secrets, found=found)
    s = _PRIVATE_KEY_RE.sub(lambda match: _mask_private_key(match=match, found=found), s)
    s = _SECRET_QUOTED_FIELD_RE.sub(masker, s)
    s = _SECRET_HEADER_RE.sub(masker, s)
    s = _SECRET_DASHED_HEADER_RE.sub(masker, s)
    s = _USER_PASSWORD_RE.sub(masker, s)
    s = _SECRET_SPACED_ASSIGNMENT_RE.sub(assignment, s)
    s = _SECRET_ASSIGNMENT_RE.sub(assignment, s)
    s = _SECRET_FLAG_RE.sub(masker, s)
    s = _CONFIG_SET_RE.sub(masker, s)
    s = _POETRY_CREDENTIALS_RE.sub(masker, s)
    s = _WANDB_LOGIN_RE.sub(masker, s)
    s = _NETRC_PASSWORD_RE.sub(masker, s)
    s = _LOGIN_SHORT_PASSWORD_RE.sub(masker, s)
    s = _HERE_STRING_RE.sub(masker, s)
    s = _PASSWORD_STDIN_RE.sub(_masker(found=found, masked=" ******** "), s)
    # after the login, here-string and --password-stdin rules: masking a word they look for (`login`, `echo`)
    # would hide the password from them
    if _extra_secret_name_res or hide_all:
        s = _mask_line_values(s=s, hide_all=hide_all, found=found)
        s = _mask_quoted_fields(s=s, hide_all=hide_all, found=found)
        s = _ANY_CONFIG_SET_RE.sub(lambda m: _mask_named_value(match=m, hide_all=hide_all, found=found), s)
        s = _ANY_DASHED_HEADER_RE.sub(lambda m: _mask_named_value(
            match=m, hide_all=hide_all and m.string[m.start() - 1:m.start()] in ("'", '"'), found=found), s)
    if _extra_secret_name_res:
        s = _mask_extra_secrets(s=s, found=found)
    if hide_all:
        s = _HIDE_ALL_ASSIGNMENT_RE.sub("\\1\\2********", s)
        s = _HIDE_ALL_FLAG_RE.sub("\\1********", s)
    return s


def _sanitize_base64_script(value, secrets=(), dont_hide_keys=(), found=None):
    # type: (str, Iterable[str], Iterable[str], Optional[set]) -> str
    """A base64-encoded script with its credentials masked (see sanitize_secrets_in_text), as is if it is not one"""
    try:
        script = base64.b64decode(value, validate=True).decode("utf-8")
    except ValueError:
        return value
    script = sanitize_secrets_in_text(s=script, secrets=secrets, dont_hide_keys=dont_hide_keys, found=found)
    return base64.b64encode(script.encode("utf-8")).decode("ascii")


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
            try:
                res = urlparse(tokens[k])
            except ValueError:
                # not a valid URL (`http://user@[fe80::1`), its password is left to sanitize_secrets_in_text
                continue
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
    def sanitize_docker_command(
            cls, session, docker_command, secret_env=None, force=False, dont_hide_keys=(), hide_all=None,
            found=None):
        # type: (Session, List[str], Optional[Mapping], bool, Iterable[str], Optional[bool], Optional[set]) -> List[str]
        """
        :param secret_env: environment variables to hide whatever their names (e.g. vault environment values):
            their `-e NAME=value` and `--env=NAME=value` values, and their values of at least
            MIN_LITERAL_SECRET_LENGTH characters wherever they appear
        :param force: mask even when agent.hide_docker_command_env_vars is disabled (e.g. to tell whether the
            command holds credentials)
        :param dont_hide_keys: names not to hide for looking like credentials (see get_dont_hide_keys). Names hidden
            by name anyway (extra_keys, the agent's own credentials, secret_env, hide_secrets_extra_patterns) stay
            hidden, and so does every value with hide_all
        :param hide_all: mask every environment variable value and the value of every NAME=VALUE assignment
            (default: agent.hide_all_values)
        :param found: if given, (name, value) is added to it for each environment variable, and for each value the
            text masking hides (see sanitize_secrets_in_text)
        """
        if not docker_command:
            return docker_command

        hide_all = _hide_all_values if hide_all is None else hide_all
        enabled = force or hide_all or (
            session.config.get('agent.hide_docker_command_env_vars.enabled', False) or ENV_DOCKER_ARGS_HIDE_ENV.get()
        )
        if not enabled:
            return docker_command

        keys = cls._get_hide_keys(session=session)
        keys.update(secret_env or ())
        dont_hide_keys = set(dont_hide_keys or ()) - keys

        parse_embedded_urls = bool(session.config.get(
            'agent.hide_docker_command_env_vars.parse_embedded_urls', True
        ))
        secrets = [str(value) for value in (secret_env or {}).values()]

        if found is not None:
            # sanitize_urls below masks the credentials in URLs without telling them: they are looked for in the
            # command as given
            for item in docker_command:
                if isinstance(item, str):
                    sanitize_secrets_in_text(s=item, dont_hide_keys=dont_hide_keys, found=found)

        skip_next = False
        result = docker_command[:]
        for i, item in enumerate(docker_command):
            if skip_next:
                skip_next = False
                continue
            try:
                # an env option and its NAME=value as two tokens, or as one --env=NAME=value, -eNAME=value,
                # -e=NAME=value or -dteNAME=value token
                attached = _ATTACHED_ENV_OPTION_RE.match(item) if isinstance(item, str) else None
                if isinstance(item, str) and _ENV_OPTION_RE.fullmatch(item):
                    index, prefix = i + 1, ""
                    skip_next = True
                elif attached:
                    index, prefix = i, attached.group()
                else:
                    index = None
                if index is not None:
                    key, sep, val = result[index][len(prefix):].partition("=")
                    if not sep:
                        continue
                    if found is not None:
                        found.add((key, val))
                    if key in ENV_DOCKER_IMAGE.vars:
                        # special case - this contains a complete docker command
                        val = " ".join(cls.sanitize_docker_command(
                            session=session, docker_command=re.split(r"\s", val), secret_env=secret_env, force=force,
                            dont_hide_keys=dont_hide_keys, hide_all=hide_all, found=found))
                    elif key in keys or is_extra_secret_name(name=key) or (
                            _SECRET_ENV_NAME_RE.match(key) and key not in dont_hide_keys):
                        val = "********"
                    else:
                        if key == "CLEARML_BOOTSTRAP_CUSTOM_CMD_BASE64":
                            # agent.docker_preprocess_bash_script in bootstrap mode: decoding it is all it takes to
                            # read it
                            val = _sanitize_base64_script(
                                value=val, secrets=secrets, dont_hide_keys=dont_hide_keys, found=found)
                        elif parse_embedded_urls:
                            val = sanitize_urls(val)[0]
                        if hide_all:
                            val = "********"
                    result[index] = "{}{}={}".format(prefix, key, val)
                elif parse_embedded_urls and not item.startswith("-"):
                    item, changed = sanitize_urls(item)
                    if changed:
                        result[i] = item
            except (KeyError, TypeError, IndexError):
                pass

        # setup scripts (extra_docker_shell_script, docker_init_bash_script) are embedded in the command
        return [
            sanitize_secrets_in_text(s=item, secrets=secrets, dont_hide_keys=dont_hide_keys, hide_all=hide_all)
            if isinstance(item, str) else item for item in result
        ]

    @classmethod
    def sanitize_container(cls, session, container, dont_hide_keys=(), hide_all=None):
        # type: (Session, Optional[Mapping], Iterable[str], Optional[bool]) -> dict
        """
        Returns a copy of a container section or a match rule (image, arguments, setup_shell_script) with the
        credentials in its arguments and setup script masked, whatever agent.hide_docker_command_env_vars.enabled
        says. Masked before serializing: the masking patterns expect shell text, not JSON-escaped text.

        :param dont_hide_keys: names not to hide for looking like credentials (see get_dont_hide_keys)
        :param hide_all: mask every value (default: agent.hide_all_values)
        """
        container = dict(container or {})
        arguments = container.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = shlex.split(arguments)
            except ValueError:
                arguments = [arguments]
        if arguments:
            container["arguments"] = cls.sanitize_docker_command(
                session=session, docker_command=[str(arg) for arg in arguments], force=True,
                dont_hide_keys=dont_hide_keys, hide_all=hide_all)
        script = container.get("setup_shell_script")
        if isinstance(script, (list, tuple)):
            # masked as the script it runs as, so a command continued on the next line is masked whole
            script = "\n".join(str(line) for line in script)
        if script:
            container["setup_shell_script"] = sanitize_secrets_in_text(
                s=str(script), dont_hide_keys=dont_hide_keys, hide_all=hide_all)
        return container

    @staticmethod
    def split_arguments(arguments):
        # type: (Union[str, Iterable, None]) -> List[str]
        """
        Docker arguments as separate words. A string (e.g. agent.default_docker.arguments given as
        "-e NAME=value --ipc=host"), or a list item that holds an option with what follows it ("-e NAME=value"), is
        split as the shell would, or on whitespace if its quotes do not close. Any other list item is one word: the
        value of the option before it ("NAME=two words"), or an environment variable with its value
        ("--env=NAME=two words", "-eNAME=two words")
        """
        words = []
        for argument in [arguments] if isinstance(arguments, str) else arguments or ():
            argument = str(argument)
            if not isinstance(arguments, str) and (
                    not argument.startswith("-") or _ATTACHED_ENV_OPTION_RE.match(argument)):
                words.append(argument)
                continue
            try:
                words += shlex.split(argument)
            except ValueError:
                words += argument.split()
        return words

    @staticmethod
    def get_dont_hide_keys(session, environment=True):
        # type: (Session, bool) -> set
        """
        agent.hide_docker_command_env_vars.dont_hide_keys and CLEARML_AGENT_DOCKER_ARGS_DONT_HIDE_ENV: names that only
        look like credentials (e.g. TOKENIZERS_PARALLELISM). Read from the agent's configuration file without the
        session's vaults (a task session, or an agent that runs a task with its owner's token, holds the owner's
        vaults), and a task must not be able to show what the agent hides. The names the agent hides by name
        (extra_keys, CLEARML_AGENT_DOCKER_ARGS_HIDE_ENV, its own credentials) stay hidden

        :param environment: also read CLEARML_AGENT_DOCKER_ARGS_DONT_HIDE_ENV. Only in the agent's own process
            (daemon, glue): in a task's container the environment is the task's
        """
        config = session.config if session.pre_vault_config is None else session.pre_vault_config
        keys = set(config.get('agent.hide_docker_command_env_vars.dont_hide_keys', None) or [])
        if environment and ENV_DOCKER_ARGS_DONT_HIDE_ENV.get():
            keys.update(shlex.split(ENV_DOCKER_ARGS_DONT_HIDE_ENV.get().strip()))
        return keys - DockerArgsSanitizer._get_hide_keys(session=session)

    @staticmethod
    def get_credential_names(session):
        # type: (Session) -> set
        """
        Names whose values are credentials whatever they look like: the names hidden by name (see _get_hide_keys)
        """
        return DockerArgsSanitizer._get_hide_keys(session=session)

    @staticmethod
    def _get_hide_keys(session):
        # type: (Session) -> set
        """
        Names whose values are hidden whatever they look like: agent.hide_docker_command_env_vars.extra_keys (the
        agent's configuration file's and those the session's vaults add: a vault cannot drop one),
        CLEARML_AGENT_DOCKER_ARGS_HIDE_ENV and the agent's own credentials
        """
        keys = set(session.config.get('agent.hide_docker_command_env_vars.extra_keys', None) or [])
        if session.pre_vault_config is not None:
            keys.update(session.pre_vault_config.get('agent.hide_docker_command_env_vars.extra_keys', None) or [])
        if ENV_DOCKER_ARGS_HIDE_ENV.get():
            keys.update(shlex.split(ENV_DOCKER_ARGS_HIDE_ENV.get().strip()))
        keys.update(
            ENV_AGENT_GIT_PASS.vars,
            ENV_AGENT_SECRET_KEY.vars,
            ENV_AWS_SECRET_KEY.vars,
            ENV_AZURE_ACCOUNT_KEY.vars,
            ENV_AGENT_AUTH_TOKEN.vars,
        )
        return keys

    @staticmethod
    def get_env_vars(docker_args):
        # type: (Optional[List[str]]) -> dict
        """
        NAME to value of the environment variables docker_args set: `-e NAME=value` and `--env NAME=value` pairs, and
        `--env=NAME=value` tokens
        """
        values = DockerArgsSanitizer._switch_values(docker_args=docker_args or [], switch="e")
        values += DockerArgsSanitizer._switch_values(docker_args=docker_args or [], switch="env")
        return dict(value.partition("=")[::2] for value in values if "=" in value)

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
                print("Failed parsing ClearML Template argument [{}] skipped: error ({})".format(token, ex))

        return full_docker_cmd
