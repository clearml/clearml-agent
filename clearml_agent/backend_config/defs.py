from os.path import expanduser
from .._vendor.pathlib2 import Path

from ..backend_config.environment import EnvEntry

ENV_VAR = 'TRAINS_ENV'
""" Name of system environment variable that can be used to specify the config environment name """


DEFAULT_CONFIG_FOLDER = 'config'
""" Default config folder to search for when loading relative to a given path """


ENV_CONFIG_PATHS = [
]


""" Environment-related config paths """


LOCAL_CONFIG_PATHS = [
    # '/etc/opt/clearml',               # used by servers for docker-generated configuration
    # expanduser('~/.clearml/config'),
]
""" Local config paths, not related to environment """


LOCAL_CONFIG_FILES = [
    expanduser('~/trains.conf'),    # used for workstation configuration (end-users, workers)
    expanduser('~/clearml.conf'),    # used for workstation configuration (end-users, workers)
]
""" Local config files (not paths) """


LOCAL_CONFIG_FILE_OVERRIDE_VAR = EnvEntry('CLEARML_CONFIG_FILE', 'TRAINS_CONFIG_FILE', )
""" Local config file override environment variable. If this is set, no other local config files will be used. """


ENV_CONFIG_PATH_OVERRIDE_VAR = EnvEntry('CLEARML_CONFIG_PATH', 'TRAINS_CONFIG_PATH', )
""" 
Environment-related config path override environment variable. If this is set, no other env config path will be used. 
"""

ENV_CONFIG_VERBOSE = EnvEntry("CLEARML_AGENT_CONFIG_VERBOSE", default=False, converter=bool)

CONFIG_FILE_ONLY_KEYS = ("agent.hide_docker_scripts", "agent.mask_task_output")
"""
Settings only the agent's configuration file sets, not an environment variable or a vault: the agent that runs a task
in a container gets its environment from the task (its docker arguments, its owner's vault environment), and with
the owner's token it loads the owner's vaults. A task must not be able to turn these off for itself.
"""

ADDITIVE_MASKING_KEYS = ("agent.hide_secrets_extra_patterns", "agent.hide_all_values")
"""
Masking settings the generic CLEARML_AGENT__... environment variables do not set, for the same reason. The
configuration file sets them, and the vaults and the CLEARML_AGENT_HIDE_SECRETS_EXTRA_PATTERNS and
CLEARML_AGENT_HIDE_ALL_VALUES environment variables can only add to them (Session.apply_secret_masking_config).
"""


class Environment(object):
    """ Supported environment names """
    default = 'default'
    demo = 'demo'
    local = 'local'


class UptimeConf(object):
    min_api_version = "2.10"
    queue_tag_on = "force_workers:on"
    queue_tag_off = "force_workers:off"
    worker_key = "force"
    worker_value_off = ["off"]
    worker_value_on = ["on"]


CONFIG_FILE_EXTENSION = '.conf'


def is_config_file(path):
    return Path(path).suffix == CONFIG_FILE_EXTENSION
