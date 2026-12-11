"""``python -m at2at1 ...`` (what the GUI runs) is the same as the ``at2at1`` command."""
import sys

from .cli import main

sys.exit(main())
