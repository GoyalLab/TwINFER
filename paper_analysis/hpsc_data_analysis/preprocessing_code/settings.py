"""Read settings.json (next to this file) and name the output folder. Helper of the preprocessing scripts."""
import json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[4]))
SETTINGS = json.loads((HERE / "settings.json").read_text())
OUT = ROOT / "final_figure_data/hpsc_data_analysis/preprocessing"
IN = ROOT / "final_figure_data/hpsc_data_analysis/input_folder"


def path(key):
    return Path(SETTINGS[key].replace("{project}", str(ROOT)))
