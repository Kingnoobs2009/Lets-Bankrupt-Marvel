"""Publish staged files exclusively, with the primary output linked last."""

import os
from pathlib import Path


def publish_new(*artifacts: tuple[Path, Path]) -> None:
    """Hard-link each staged file to a new name on its own filesystem."""
    published = []
    try:
        for staged, target in artifacts:
            os.link(staged, target)
            published.append((staged, target))
    except BaseException:
        for staged, target in reversed(published):
            # Leave a concurrent replacement alone if our link was removed.
            try:
                if os.path.samestat(staged.stat(), target.lstat()):
                    target.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
        raise
