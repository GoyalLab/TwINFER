"""Read settings.json (next to this file) and name the output folder. Helper of the preprocessing scripts."""
# %% Imports
import json, os
from pathlib import Path

# %% Settings
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[4]))
SETTINGS = json.loads((HERE / "settings.json").read_text())
OUT = ROOT / "final_figure_data/hpsc_data_analysis/preprocessing"
IN = ROOT / "final_figure_data/hpsc_data_analysis/input_folder"


# %% Functions
def path(key):
    """Path of a settings entry, with ``{project}`` replaced by the project root."""
    return Path(SETTINGS[key].replace("{project}", str(ROOT)))
