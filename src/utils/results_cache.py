"""
Stale-result guard for the resumable T10 scripts.

The T10 phase scripts skip every feature set whose result is already stored in
their output folder ("already completed, skipping"). After the input data or
the CV protocol change, that silently re-reports OLD numbers (and Phase 8 would
copy an old model). ``ensure_fresh_results`` fingerprints the inputs and, when
they differ from the fingerprint stored with the results, moves the old result
files into a ``_stale_<timestamp>`` sub-folder so the phase recomputes
everything.
"""

import hashlib
import shutil
import time
from pathlib import Path

FINGERPRINT_FILE = ".data_fingerprint"
RESULT_SUFFIXES = {".json", ".joblib", ".csv", ".png"}


def data_fingerprint(paths, extra: str = "") -> str:
    h = hashlib.sha256()
    for p in sorted(Path(p) for p in paths if p is not None):
        if p.exists():
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
        else:
            h.update(f"{p.name}:missing".encode())
    h.update(extra.encode())
    return h.hexdigest()[:16]


def ensure_fresh_results(output_dir, data_paths, extra: str = "") -> bool:
    """Return True if existing results were kept, False if they were moved away."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fp_path = output_dir / FINGERPRINT_FILE
    current = data_fingerprint(data_paths, extra)

    if fp_path.exists() and fp_path.read_text().strip() == current:
        return True

    old_files = [f for f in output_dir.iterdir()
                 if f.is_file() and f.suffix in RESULT_SUFFIXES]
    if old_files:
        stale = output_dir / f"_stale_{time.strftime('%Y%m%d_%H%M%S')}"
        stale.mkdir(exist_ok=True)
        for f in old_files:
            shutil.move(str(f), str(stale / f.name))
        print(f"[results_cache] inputs changed: moved {len(old_files)} old result "
              f"files from {output_dir.name} to {stale.name}; recomputing.")
    fp_path.write_text(current)
    return False
