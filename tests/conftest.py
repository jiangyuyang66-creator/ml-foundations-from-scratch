"""Shared test configuration.

Adds the ``src/`` directory to ``sys.path`` once so that individual test
modules do not need to repeat the path manipulation.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
