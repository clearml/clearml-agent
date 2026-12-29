from __future__ import print_function, unicode_literals

import json
import logging
import os
import platform
import re
import sys
from copy import deepcopy
from fnmatch import fnmatchcase
from typing import Any, Callable, Iterable

from ._vendor import attr
from ._vendor.pathlib2 import Path

from clearml_agent.external.pyhocon import ConfigFactory, HOCONConverter, ConfigTree
from clearml_agent.backend_api.session import Session as _Session, Request
from clearml_agent.backend_api.session.client import APIClient
from clearml_agent.backend_config.defs import LOCAL_CONFIG_FILE_OVERRIDE_VAR, LOCAL_CONFIG_FILES
from clearml_agent.definitions import ENVIRONMENT_CONFIG, ENV_TASK_EXECUTE_AS_USER, ENVIRONMENT_BACKWARD_COMPATIBLE
from clearml_agent.errors import APIError
from clearml_agent.helper.base import HOCONEncoder
from clearml_agent.helper.process import Argv
from clearml_agent.helper.docker_args import (
    DOCKER_SCRIPT_KEYS,
    DockerArgsSanitizer,
    configure_secret_masking,
    is_extra_secret_name,
    sanitize_secrets_in_text,
    sanitize_urls,
    secret_masking_settings,
)
from .version import __version__

POETRY = "poetry"
UV = "uv"


@attr.s
class ConfigValue(object):

    """
    Manages a single config key
    """

    config = attr.ib(type=ConfigTree)
    key = attr.ib(type=str)

    def get(self, default=None):
        """
        Get value of key with default
        """
        return self.config.get(self.key, default=default)

    def set(self, value):
        """
        Change the value of key
        """
        self.config.put(self.key, value)

    def modify(self, fn):
        # type: (Callable[[Any], Any]) -> ()
        """
        Change the value of a key using a function
        """
        self.set(fn(self.get()))


def tree(*args):
    """
    Helper function for creating config trees
    """
    return ConfigTree(args)


def get_config_file_switch(session, key):
    # type: (Any, str) -> bool
    """
    One of backend_config.defs.CONFIG_FILE_ONLY_KEYS (default true) as the agent's configuration file sets it: without
    the user's vaults the session merged in (the task owner's, for an agent that runs a task with the owner's token)
    """
    config = session.config if session.pre_vault_config is None else session.pre_vault_config
    value = config.get(key, True)
    # a quoted value ("false") is read as a boolean, and an empty one (`mask_task_output: null`) is the default
    if isinstance(value, str):
        value = value.strip().lower() not in ("false", "no", "off", "0") if value.strip() else None
    return True if value is None else bool(value)


_PRINTOUT_DEFAULTS = {
    "dont_hide_secrets": ("^enable_git_ask_pass$", "^hide_secrets_extra_patterns$"),
    "hide_secrets": (
        "^sanitize_config_printout$", "secret", "pass", "token", "account_key", "access_key", "^key$", "contents",
        "^auto_scaler$",
    ),
    "hide_secrets_recursive": ("^environment$",),
    "docker_commands": ("^extra_docker_arguments$",),
    "urls": ("^extra_index_url$",),
}


def _printout_rules(config, key):
    """The key patterns of agent.sanitize_config_printout.<key>"""
    return [
        re.compile(x, re.IGNORECASE)
        for x in config.get(f"agent.sanitize_config_printout.{key}", default=_PRINTOUT_DEFAULTS[key])
    ]


# files whose contents are a credential whatever their names look like (is_credential_name also takes names such as
# token, api_key.json and .git-credentials)
_CREDENTIAL_FILE_NAMES = ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "*.pem", "*.key", "*.p12", "*.pfx", "secrets.*",
                          ".netrc", ".pgpass", "credentials*")


def get_config_secret_values(config):
    # type: (Any) -> set
    """
    (name, value) for every text value of the configuration, named by its key (a list's items by the list's key), and
    for each credential the printouts' masking finds in it (see sanitize_secrets_in_text). Which of them are masked
    in task output is decided by name (Worker._set_log_secrets). agent.sanitize_config_printout and
    agent.hide_secrets_extra_patterns are left out: they hold key patterns (`contents`, `account_key`), and a broad
    extra pattern would match their names
    """
    found = set()

    def add(name, value):
        if isinstance(value, dict):
            # a `files` entry's contents is also named by its file name (~/.cache/huggingface/token,
            # ~/.git-credentials), or is a credential by it (~/.ssh/id_rsa, ~/.netrc)
            if isinstance(value.get("path"), str) and isinstance(value.get("contents"), str):
                file_name = os.path.basename(value["path"])
                credential_file = any(fnmatchcase(file_name.lower(), pattern) for pattern in _CREDENTIAL_FILE_NAMES)
                found.add((None if credential_file else file_name, value["contents"].strip()))
            for key, item in value.items():
                add(name=key, value=item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                add(name=name, value=item)
        elif isinstance(value, str):
            found.add((name, value))
            sanitize_secrets_in_text(s=value, found=found)

    values = config.as_plain_ordered_dict()
    agent = values.get("agent")
    if isinstance(agent, dict):
        # names and key patterns, not secrets: extra_keys and dont_hide_keys hold names, sanitize_config_printout and
        # hide_secrets_extra_patterns key patterns (a broad extra pattern would match their names)
        values = dict(values, agent={k: v for k, v in agent.items() if k not in (
            "hide_docker_command_env_vars", "sanitize_config_printout", "hide_secrets_extra_patterns")})
    add(name=None, value=values)
    return found


class Session(_Session):
    version = __version__
    force_debug = False

    def __init__(self, *args, **kwargs):
        # make sure we set the environment variable so the parent session opens the correct file
        if kwargs.get('config_file'):
            config_file = Path(os.path.expandvars(kwargs.get('config_file'))).expanduser().absolute().as_posix()
            kwargs['config_file'] = config_file
            LOCAL_CONFIG_FILE_OVERRIDE_VAR.set(config_file)
            if not Path(config_file).is_file():
                raise ValueError("Could not open configuration file: {}".format(config_file))

        cpu_only = kwargs.get('cpu_only')
        if cpu_only:
            Session.set_nvidia_visible_env('none')

        if kwargs.get('gpus') and not os.environ.get('KUBERNETES_SERVICE_HOST') \
                and not os.environ.get('KUBERNETES_PORT'):
            # CUDA_VISIBLE_DEVICES does not support 'all'
            if kwargs.get('gpus') == 'all':
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
                os.environ['NVIDIA_VISIBLE_DEVICES'] = kwargs.get('gpus')
            else:
                Session.set_nvidia_visible_env(kwargs.get('gpus'))

        if kwargs.get('only_load_config'):
            from clearml_agent.backend_api.config import load
            self.config = load()
        else:
            super(Session, self).__init__(*args, **kwargs)

        self.apply_secret_masking_config()

        # set force debug mode, if it's on:
        if Session.force_debug:
            self.config["agent"]["debug"] = True

        self.log = self.get_logger(__name__)
        self.trace = kwargs.get('trace', False)
        self._config_file = kwargs.get('config_file') or LOCAL_CONFIG_FILE_OVERRIDE_VAR.get()
        if not self._config_file:
            for f in reversed(LOCAL_CONFIG_FILES):
                if os.path.exists(os.path.expanduser(os.path.expandvars(f))):
                    self._config_file = f
                    break
        self._api_client = None
        # HACK make sure we have python version to execute,
        # if nothing was specific, use the one that runs us
        def_python = ConfigValue(self.config, "agent.default_python")
        if not def_python.get():
            def_python.set("{version.major}.{version.minor}".format(version=sys.version_info))

        # HACK: backwards compatibility
        if ENVIRONMENT_BACKWARD_COMPATIBLE.get():
            os.environ['ALG_CONFIG_FILE'] = self._config_file
            os.environ['SM_CONFIG_FILE'] = self._config_file

        if not self.config.get('api.host', None) and self.config.get('api.api_server', None):
            self.config['api']['host'] = self.config.get('api.api_server')

        # initialize nvidia visibility variables
        os.environ['CUDA_DEVICE_ORDER'] = "PCI_BUS_ID"
        if os.environ.get('NVIDIA_VISIBLE_DEVICES') and not os.environ.get('CUDA_VISIBLE_DEVICES'):
            # do not create CUDA_VISIBLE_DEVICES if it doesn't exist, it breaks TF/PyTotch CUDA detection
            # os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('NVIDIA_VISIBLE_DEVICES')
            pass
        elif os.environ.get('CUDA_VISIBLE_DEVICES') and not os.environ.get('NVIDIA_VISIBLE_DEVICES'):
            os.environ['NVIDIA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES')

        # override with environment variables
        # cuda_version & cudnn_version are overridden with os.environ here, and normalized in the next section
        for config_key, env_config in ENVIRONMENT_CONFIG.items():
            # check if the property is of a list:
            if config_key.endswith('.0'):
                if all(not i.get() for i in env_config.values()):
                    continue
                parent = config_key.partition('.0')[0]
                if not self.config[parent]:
                    self.config.put(parent, [])

                self.config.put(parent, self.config[parent] + [ConfigTree((k, v.get()) for k, v in env_config.items())])
                continue

            value = env_config.get()
            if not value:
                continue
            env_key = ConfigValue(self.config, config_key)
            env_key.set(value)

        # initialize cuda versions
        try:
            from clearml_agent.helper.package.requirements import RequirementsManager
            agent = self.config['agent']
            agent['cuda_version'], agent['cudnn_version'] = \
                RequirementsManager.get_cuda_version(self.config) if not cpu_only else ('0', '0')
        except Exception:
            pass

        # initialize worker name
        worker_name = ConfigValue(self.config, "agent.worker_name")
        if not worker_name.get():
            worker_name.set(platform.node())

        if not kwargs.get('only_load_config'):
            self.create_cache_folders()

    @property
    def api_client(self):
        if self._api_client is None:
            self._api_client = APIClient(session=self, api_version="2.5")
        return self._api_client

    @api_client.setter
    def api_client(self, value):
        self._api_client = value

    @staticmethod
    def get_logger(name):
        logger = logging.getLogger(name)
        logger.propagate = True
        return TrainsAgentLogger(logger)

    @staticmethod
    def set_debug_mode(enable):
        if enable:
            import logging
            logging.basicConfig(level=logging.DEBUG)
        Session.force_debug = enable

    @property
    def debug_mode(self):
        return Session.force_debug or self.config.get("agent.debug", False)

    @property
    def config_file(self):
        return self._config_file

    def create_cache_folders(self, slot_index=0):
        """
        create and update the cache folders
        notice we support multiple instances sharing the same cache on some folders
        and on some we use "instance slot" numbers in order to differentiate between the different instances running
        notice slot_index=0 is the default, meaning no suffix is added to the singleton_folders

        Note: do not call this function twice with non zero slot_index
            it will add a suffix to the folders on each call

        :param slot_index: integer
        """

        # create target folders:
        folder_keys = ('agent.venvs_dir', 'agent.vcs_cache.path',
                       'agent.pip_download_cache.path',
                       'agent.docker_pip_cache', 'agent.docker_apt_cache')
        singleton_folders = ('agent.venvs_dir', 'agent.docker_apt_cache')

        if ENV_TASK_EXECUTE_AS_USER.get():
            folder_keys = tuple(list(folder_keys) + ['sdk.storage.cache.default_base_dir'])
            singleton_folders = tuple(list(singleton_folders) + ['sdk.storage.cache.default_base_dir'])

        for key in folder_keys:
            folder_key = ConfigValue(self.config, key)
            if not folder_key.get():
                continue

            if slot_index and key in singleton_folders:
                f = folder_key.get()
                if f.endswith(os.path.sep):
                    f = f[:-1]
                folder_key.set(f + '.{}'.format(slot_index))

            # update the configuration for full path
            folder = Path(os.path.expandvars(folder_key.get())).expanduser().absolute()
            folder_key.set(folder.as_posix())
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except:
                pass

    def apply_secret_masking_config(self):
        # The configuration file's settings (pre_vault_config, before the vaults were merged in) are kept whatever the
        # vaults set: the agent that runs a task loads its owner's vaults. A vault, like the CLEARML_AGENT_HIDE_*
        # environment variables, can add patterns and turn hide_all_values on, not remove or turn off what the file
        # sets. The generic CLEARML_AGENT__... variables do not set them (ADDITIVE_MASKING_KEYS).
        configs = [self.config] if self.pre_vault_config is None else [self.pre_vault_config, self.config]
        configure_secret_masking(layers=[
            (config.get("agent.hide_secrets_extra_patterns", None), config.get("agent.hide_all_values", False))
            for config in configs
        ])

    def print_configuration(self):
        # the rules from the agent's configuration file: an agent that runs a task with its owner's token loads the
        # owner's vaults, which must not be able to show what the rules hide
        rules = self.config if self.pre_vault_config is None else self.pre_vault_config
        dont_hide_secret_keys = _printout_rules(config=rules, key="dont_hide_secrets")
        hide_secret_keys = _printout_rules(config=rules, key="hide_secrets")
        # the patterns in effect: the configuration file's, and what vaults and the environment add to them
        extra_patterns, hide_all_values = secret_masking_settings()
        hide_secret_section_keys = _printout_rules(config=rules, key="hide_secrets_recursive")
        docker_cmd_keys = _printout_rules(config=rules, key="docker_commands")
        urls_keys = _printout_rules(config=rules, key="urls")
        if self.pre_vault_config is not None:
            # and the rules the vaults add (a company-wide rule): they can hide more, not show more
            hide_secret_keys += _printout_rules(config=self.config, key="hide_secrets")
            hide_secret_section_keys += _printout_rules(config=self.config, key="hide_secrets_recursive")
            docker_cmd_keys += _printout_rules(config=self.config, key="docker_commands")
            urls_keys += _printout_rules(config=self.config, key="urls")

        # remove all the secrets from the print
        def recursive_remove_secrets(dictionary, hide_values=False):
            for k in list(dictionary):
                if not any(r.search(k) for r in dont_hide_secret_keys):
                    # an extra pattern is matched as in the printed text (customer-id and sentry.dsn are customer_id
                    # and sentry_dsn). The values of a section it names are masked and its keys shown, so the
                    # patterns in effect stay readable when one names the agent section
                    extra = is_extra_secret_name(name=str(k))
                    if any(r.search(k) for r in hide_secret_keys) or (
                        (hide_all_values or hide_values or extra) and not isinstance(dictionary[k], dict)
                    ):
                        dictionary[k] = '****'
                        continue
                    if extra:
                        recursive_remove_secrets(dictionary[k], hide_values=True)
                        continue
                    if any(r.search(k) for r in hide_secret_section_keys):
                        dictionary[k] = {key: '****' for key in dictionary[k]} \
                            if isinstance(dictionary[k], dict) else '****'
                        continue
                if any(r.search(k) for r in urls_keys):
                    value = dictionary.get(k, None)
                    if isinstance(value, str):
                        dictionary[k] = sanitize_urls(value)[0]
                    elif isinstance(value, (list, tuple)):
                        dictionary[k] = [sanitize_urls(v)[0] for v in value]
                    elif isinstance(value, dict):
                        dictionary[k] = {k_: sanitize_urls(v)[0] for k_, v in value.items()}
                if isinstance(dictionary.get(k, None), dict):
                    recursive_remove_secrets(dictionary[k], hide_values=hide_values)
                elif isinstance(dictionary.get(k, None), (list, tuple)):
                    if any(r.match(k) for r in docker_cmd_keys):
                        dictionary[k] = DockerArgsSanitizer.sanitize_docker_command(self, dictionary[k])
                    dictionary[k] = [
                        sanitize_secrets_in_text(item) if isinstance(item, str) else item for item in dictionary[k]
                    ]
                    for item in dictionary[k]:
                        if isinstance(item, dict):
                            recursive_remove_secrets(item)
                elif isinstance(dictionary.get(k, None), str):
                    dictionary[k] = sanitize_secrets_in_text(dictionary[k])

        config = deepcopy(self.config.to_dict())
        # remove the env variable, it's not important
        config.pop('env', None)
        if extra_patterns and isinstance(config.get("agent"), dict):
            # the patterns in effect: the configuration file's together with what vaults and the environment add
            config["agent"]["hide_secrets_extra_patterns"] = [regex.pattern for regex in extra_patterns]
        # hide_all_values hides them too, also from a sanitize_config_printout.dont_hide_secrets pattern
        hide_docker_scripts = get_config_file_switch(session=self, key="agent.hide_docker_scripts") or hide_all_values
        if hide_docker_scripts and isinstance(config.get("agent"), dict):
            for key in DOCKER_SCRIPT_KEYS:
                name = key.partition(".")[2]
                if config["agent"].get(name):
                    config["agent"][name] = '****'
        if extra_patterns or hide_all_values or hide_secret_keys or hide_secret_section_keys or docker_cmd_keys or \
                urls_keys:
            recursive_remove_secrets(config)
        # remove logging.loggers.urllib3.level from the print
        try:
            config['logging']['loggers']['urllib3'].pop('level', None)
        except (KeyError, TypeError, AttributeError):
            pass
        try:
            config['logging'].pop('version', None)
        except (KeyError, TypeError, AttributeError):
            pass
        config = ConfigFactory.from_dict(config)
        self.log.debug("Run by interpreter: %s", sys.executable)
        print(
            "Current configuration (clearml_agent v{}, location: {}):\n"
            "----------------------\n{}\n".format(
                self.version, self._config_file, HOCONConverter.convert(config, "properties")
            )
        )

    def send_api(self, request):
        # type: (Request) -> Any
        result = self.send(request)
        if not result.ok():
            raise APIError(result)
        if not result.response:
            raise APIError(result, extra_info="Invalid response")
        return result.response

    def get(self, service, action, version=None, headers=None,
            data=None, json=None, async_enable=False, **kwargs):
        return self._manual_request(service=service, action=action,
                                    version=version, method=Request.def_method, headers=headers,
                                    data=data, async_enable=async_enable,
                                    json=json or kwargs)

    def post(self, service, action, version=None, headers=None,
             data=None, json=None, async_enable=False, **kwargs):
        return self._manual_request(service=service, action=action,
                                    version=version, method="post", headers=headers,
                                    data=data, async_enable=async_enable,
                                    json=json or kwargs)

    def _manual_request(self, service, action, version=None, method=Request.def_method, headers=None,
            data=None, json=None, async_enable=False, **kwargs):

        res = self.send_request(service=service, action=action,
                                version=version, method=method, headers=headers,
                                data=data, async_enable=async_enable,
                                json=json or kwargs)

        try:
            res_json = res.json()
            return_code = res_json["meta"]["result_code"]
        except (ValueError, KeyError, TypeError):
            raise APIError(res)

        # check return code
        if return_code != 200:
            raise APIError(res)

        return res_json["data"]

    def to_json(self):
        return json.dumps(
            self.config.as_plain_ordered_dict(), cls=HOCONEncoder, indent=4
        )

    def command(self, *args):
        return Argv(*args, log=self.get_logger(Argv.__module__))

    @staticmethod
    def set_nvidia_visible_env(gpus):
        if not gpus:
            gpus = ""
        visible_env = gpus.replace(".", ":") if isinstance(gpus, str) else \
            ','.join(str(g).replace(".", ":") for g in gpus)

        os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['NVIDIA_VISIBLE_DEVICES'] = visible_env

    @staticmethod
    def get_nvidia_visible_env():
        visible_env = os.environ.get('NVIDIA_VISIBLE_DEVICES') or os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible_env is None:
            return None
        visible_env = str(visible_env).replace(":", ".")
        return visible_env


@attr.s
class TrainsAgentLogger(object):
    """
    Proxy around logging.Logger because inheriting from it is difficult.
    """

    logger = attr.ib(type=logging.Logger)

    def _log_with_error(self, level, *args, **kwargs):
        """
        Include error information when in debug mode
        """
        kwargs.setdefault("exc_info", self.logger.isEnabledFor(logging.DEBUG))
        return self.logger.log(level, *args, **kwargs)

    def warning(self, *args, **kwargs):
        return self._log_with_error(logging.WARNING, *args, **kwargs)

    def error(self, *args, **kwargs):
        return self._log_with_error(logging.ERROR, *args, **kwargs)

    def __getattr__(self, item):
        return getattr(self.logger, item)

    def __call__(self, *args, **kwargs):
        """
        Compatibility with old ``Command.log()`` method
        """
        return self.logger.info(*args, **kwargs)


def normalize_cuda_version(value):
    # type: (Any) -> str
    """
    Take variably formatted cuda version string/number and return it in the same format:
    string decimal representation of 10 * major + minor.

    >>> normalize_cuda_version(100)
    '100'
    >>> normalize_cuda_version("100")
    '100'
    >>> normalize_cuda_version(10)
    '10'
    >>> normalize_cuda_version(10.0)
    '100'
    >>> normalize_cuda_version("10.0")
    '100'
    >>> normalize_cuda_version("10.0.130")
    '100'
    """
    value = str(value)
    if "." in value:
        try:
            value = str(int(float(".".join(value.split(".")[:2])) * 10))
        except (ValueError, TypeError):
            pass
    return value
