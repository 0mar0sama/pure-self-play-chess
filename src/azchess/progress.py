"""tqdm progress bars with ETA; silent no-op if tqdm is missing/disabled."""
from __future__ import annotations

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


def progress_bar(total, desc, unit, enabled=True):
    if not enabled or tqdm is None or not total:
        return _NoOp()
    return tqdm(total=total, desc=desc, unit=unit, dynamic_ncols=True)
