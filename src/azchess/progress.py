"""tqdm progress bars with ETA; silent no-op if tqdm is missing/disabled."""
from __future__ import annotations

import time

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


class _NoOp:
    def update(self, n=1): pass
    def set_postfix(self, **kw): pass
    def close(self): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass


class _Throttled:
    """Redraw at most once per second.

    tqdm's mininterval does not throttle set_postfix(refresh=True), and
    dynamic-task progress callbacks fire many times per second, spamming
    redirected logs with repeated bar lines. Buffer updates/postfix and
    flush at most 1/sec; always flush on close.
    """

    def __init__(self, bar):
        self._bar = bar
        self._pending = 0
        self._postfix = None
        self._last = 0.0

    def _flush(self, force=False):
        now = time.monotonic()
        if not force and now - self._last < 1.0:
            return
        self._last = now
        if self._postfix is not None:
            self._bar.set_postfix(refresh=False, **self._postfix)
            self._postfix = None
        if self._pending:
            self._bar.update(self._pending)
            self._pending = 0
        elif force:
            self._bar.refresh()

    def update(self, n=1):
        self._pending += n
        self._flush()

    def set_postfix(self, **kw):
        kw.pop("refresh", None)
        self._postfix = kw
        self._flush()

    def refresh(self):
        self._flush()

    def close(self):
        self._flush(force=True)
        self._bar.close()

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def progress_bar(total, desc, unit, enabled=True):
    if not enabled or tqdm is None or not total:
        return _NoOp()
    return _Throttled(
        tqdm(total=total, desc=desc, unit=unit, dynamic_ncols=True, mininterval=1.0)
    )
