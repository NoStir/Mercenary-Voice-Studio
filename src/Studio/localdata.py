"""User files are independent of the extracted application."""
from pathlib import Path
import os

DATA=Path(os.environ.get("LOCALAPPDATA") or Path.home()/"AppData"/"Local")/"Mercenary Voice Studio"
