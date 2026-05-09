import sys

def _require_python() -> None:
    if sys.version_info >= (3, 13):
        print("Нужен Python 3.11 или 3.12 для PySpark.", file=sys.stderr)
        sys.exit(2)
