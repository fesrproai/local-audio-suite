"""Clear domain errors for Local Audio Suite."""


class AudioSuiteError(Exception):
    """Base error for actionable user-facing failures."""


class MissingModelError(AudioSuiteError):
    """Raised when local model weights are missing or an optional backend is not installed."""


class BadInputError(AudioSuiteError):
    """Raised when a batch file, prompt, parameter, or duration is invalid."""


class EncoderError(AudioSuiteError):
    """Raised when optional MP3 encoding via ffmpeg fails or ffmpeg is unavailable."""
