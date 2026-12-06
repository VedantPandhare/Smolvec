"""Errors that map to CLI exit codes (SPEC §7)."""


class SmolvecError(Exception):
    """Base class. `exit_code` is what the CLI exits with."""

    exit_code = 1


class ConfigError(SmolvecError):
    """Bad usage or configuration."""

    exit_code = 2


class SourceError(SmolvecError):
    """The vector DB or input files could not be read."""

    exit_code = 3


class PreflightStop(SmolvecError):
    """A pre-flight hard stop: not enough disk, or over a budget cap."""

    exit_code = 4
