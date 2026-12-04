#!/usr/bin/env python3
"""Backward-compatible launcher for Topdon TC001 Thermal Camera Viewer."""

from tc001.app import main


if __name__ == "__main__":
    raise SystemExit(main())