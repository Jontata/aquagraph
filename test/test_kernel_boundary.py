"""Numba is imported only inside aquagraph._kernels."""

import re
from pathlib import Path

import aquagraph

NUMBA_IMPORT = re.compile(r"^\s*(import|from)\s+numba\b", re.MULTILINE)


def test_numba_is_imported_only_in_kernels() -> None:
    package = Path(aquagraph.__file__).parent
    offenders = [
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "_kernels" not in path.relative_to(package).parts
        and NUMBA_IMPORT.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
