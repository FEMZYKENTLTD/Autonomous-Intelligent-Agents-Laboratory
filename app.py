"""Run the laboratory with:  streamlit run app.py"""

import sys
from pathlib import Path

SOURCE = str(Path(__file__).resolve().parent / "src")
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from aial.interface.app import main  # noqa: E402

main()
