import pytest

from smolvec.config import TEMPLATE, Config, load_config
from smolvec.errors import ConfigError


def test_missing_file_gives_defaults(tmp_path):
    assert load_config(tmp_path / "nope.toml") == Config()
    assert load_config(None).sample.mode == "auto"


def test_template_is_valid(tmp_path):
    f = tmp_path / "smolvec.toml"
    f.write_text(TEMPLATE)
    cfg = load_config(f)
    assert cfg.source.type == "chroma"
    assert cfg.sample.queries == 5000


def test_unknown_key_in_known_section_is_an_error(tmp_path):
    f = tmp_path / "smolvec.toml"
    f.write_text('[source]\ntype = "files"\ncolection = "typo"\n')
    with pytest.raises(ConfigError, match="colection"):
        load_config(f)


def test_unknown_sections_are_ignored(tmp_path):
    f = tmp_path / "smolvec.toml"
    f.write_text('[embedder]\nkind = "none"\n')
    assert load_config(f) == Config()


def test_invalid_toml(tmp_path):
    f = tmp_path / "smolvec.toml"
    f.write_text("[source\n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(f)
