"""Exceptions raised by the data pipeline (in their own module to avoid import cycles)."""


class RawDataMissingError(FileNotFoundError):
    """Raised when one or more raw M5 files are not where the config expects them."""


class DataContractError(ValueError):
    """Raised when data violates the Phase 1 data contract."""
