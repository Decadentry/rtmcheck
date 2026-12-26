"""Allow ``python -m rtmcheck``."""
import sys

from .cli import main

sys.exit(main())
