"""Input preconditions and actionable failure messages.

WHY THIS EXISTS
---------------
The pipeline is a chain: stage 3 needs stage 1's output, stage 5 needs stage 3's,
stage 8 needs both. Run one out of order and, before this module existed, you got
a raw ``FileNotFoundError`` forty frames deep inside pandas or rasterio. The
traceback named a path but never the thing a person actually needs to know:
*which command to run next*.

Every stage now declares its preconditions up front through :func:`require_file`
and reports a missing one as a single clear line naming the stage that produces
it. The traceback is suppressed because it carries no information the message
does not -- a missing input is an expected operating condition, not a crash.

Usage::

    from ..common.inputs import MissingInputError, require_file, run_stage

    path = require_file(cfg.path("interim", "rain_hourly_x.csv"),
                        what="hourly rainfall for x",
                        produced_by="scripts/01_ingest.py --event x")

    if __name__ == "__main__":
        raise SystemExit(run_stage(main, log))
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

__all__ = [
    "MissingInputError",
    "require_any",
    "require_dir",
    "require_file",
    "run_stage",
]


class MissingInputError(RuntimeError):
    """A required pipeline input is absent.

    Raised instead of ``FileNotFoundError`` so the stage runner can recognise an
    expected precondition failure and print guidance rather than a traceback.
    """

    def __init__(self, message: str, path: Path | None = None,
                 produced_by: str | None = None):
        super().__init__(message)
        self.path = path
        self.produced_by = produced_by


def require_file(path: Path, what: str, produced_by: str,
                 hint: str | None = None) -> Path:
    """Assert that a required input file exists, or raise :class:`MissingInputError`.

    Parameters
    ----------
    path
        The file the caller is about to read.
    what
        Plain-language name of the input, e.g. ``"hourly rainfall series"``.
    produced_by
        The exact command that creates it, e.g. ``"scripts/01_ingest.py"``.
        This is the part that makes the error actionable, so it is required
        rather than optional.
    hint
        Optional extra context, e.g. a note that the input is expected to be
        absent for a particular event.

    Returns the path unchanged, so it can be used inline.
    """
    path = Path(path)
    if path.exists():
        return path
    msg = ("Missing {what}:\n    {path}\n"
           "  This is produced by: {produced_by}\n"
           "  Run that first, then re-run this stage.").format(
        what=what, path=path, produced_by=produced_by)
    if hint:
        msg += "\n  Note: {}".format(hint)
    raise MissingInputError(msg, path=path, produced_by=produced_by)


def require_dir(path: Path, what: str, produced_by: str,
                pattern: str = "*") -> Path:
    """Assert that a directory exists and contains at least one matching file."""
    path = Path(path)
    if path.is_dir() and any(path.glob(pattern)):
        return path
    msg = ("Missing {what}:\n    {path} (expected files matching {pattern!r})\n"
           "  This is produced by: {produced_by}\n"
           "  Run that first, then re-run this stage.").format(
        what=what, path=path, pattern=pattern, produced_by=produced_by)
    raise MissingInputError(msg, path=path, produced_by=produced_by)


def require_any(paths: list[Path], what: str, produced_by: str) -> Path:
    """Return the first path that exists, or raise naming all the candidates."""
    for p in paths:
        if Path(p).exists():
            return Path(p)
    listed = "\n    ".join(str(p) for p in paths)
    msg = ("Missing {what}. None of these exist:\n    {listed}\n"
           "  These are produced by: {produced_by}").format(
        what=what, listed=listed, produced_by=produced_by)
    raise MissingInputError(msg, produced_by=produced_by)


def run_stage(main: Callable[[], int], log: logging.Logger) -> int:
    """Run a stage's ``main()``, turning expected failures into clean messages.

    Returns the process exit code:
      * whatever ``main()`` returned, on success;
      * ``2`` for a missing pipeline input (an expected operating condition);
      * ``130`` if the user interrupted.

    An unexpected exception is deliberately NOT swallowed -- a real bug should
    still produce a full traceback, because that one *is* information.
    """
    try:
        return int(main())
    except MissingInputError as exc:
        log.error("=" * 68)
        log.error("CANNOT RUN THIS STAGE YET")
        log.error("=" * 68)
        for line in str(exc).splitlines():
            log.error("%s", line)
        log.error("=" * 68)
        return 2
    except KeyboardInterrupt:
        log.warning("Interrupted by user.")
        return 130
