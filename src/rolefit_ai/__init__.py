"""RoleFit AI — CV tailoring grounded in the user's real experience."""

__version__ = "0.1.0"


def main() -> None:
    import sys

    from rolefit_ai.cli import main as cli_main

    sys.exit(cli_main())
