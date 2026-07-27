from __future__ import annotations

import os
import sys


os.environ.setdefault("MPLBACKEND", "Agg")

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
NEW_CODE_DIR = os.path.join(ROOT_DIR, "code")

if NEW_CODE_DIR in sys.path:
    sys.path.remove(NEW_CODE_DIR)
sys.path.insert(0, NEW_CODE_DIR)

from main_gui import MainApp


if __name__ == "__main__":
    app = MainApp()
    app.mainloop()
