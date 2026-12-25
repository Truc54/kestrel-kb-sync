from __future__ import annotations

import os
import sys


def main() -> None:
    args = sys.argv[1:]
    if not args:
        os.execvp(sys.executable, [sys.executable, "main.py"])
    if args[0].startswith("-"):
        os.execvp(sys.executable, [sys.executable, "main.py", *args])
    if args[0].endswith(".py"):
        os.execvp(sys.executable, [sys.executable, *args])
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
