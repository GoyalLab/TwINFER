"""Read a settings file whose paths may contain environment variables such as $TWINFER_PROJECT_ROOT."""
# %% Imports
import json
import os
import re
import sys
from pathlib import Path


# %% Functions
def read_json_settings(path):
    """Read a json settings file and fill in its environment variables.

    Input     path: the settings file
    Output    dictionary of the settings; stops with a message if a variable is not set
    Example   read_json_settings("settings.json")["runs"]
    """
    text = os.path.expandvars(Path(path).read_text())
    unset = sorted(set(re.findall(r"\$\{?\w+\}?", text)))
    if unset:
        sys.exit(f"{path}: {', '.join(unset)} not set (source env.sh first)")
    return json.loads(text)
