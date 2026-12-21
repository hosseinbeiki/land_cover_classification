"""Tehran land-cover classification."""

import sys

# Windows consoles (cp1252) crash on the emoji used in log messages when the
# output is piped (e.g. `| Tee-Object`). Force UTF-8 on the std streams.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # not a TextIOWrapper (e.g. captured by pytest)
        pass
