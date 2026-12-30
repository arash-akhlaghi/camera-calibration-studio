"""Application entrypoint delegating to the zero-terminal bootstrapper."""

from __future__ import annotations

from .launcher import main


if __name__ == "__main__":
    raise SystemExit(main())
