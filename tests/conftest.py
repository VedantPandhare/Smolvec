import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("SMOLVEC_SLOW"):
        return
    skip = pytest.mark.skip(reason="slow: set SMOLVEC_SLOW=1 to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
