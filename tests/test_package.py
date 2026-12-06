from importlib.metadata import version

import smolvec


def test_version_matches_package_metadata():
    assert smolvec.__version__ == version("smolvec")
