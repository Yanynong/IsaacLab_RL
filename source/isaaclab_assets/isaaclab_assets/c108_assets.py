# Copyright (c) 2026, C108 project contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Helpers for locating the external USD assets used by the C108 tasks."""

from __future__ import annotations

import os


C108_ASSET_ROOT = os.path.abspath(
    os.path.expandvars(os.path.expanduser(os.environ.get("C108_ASSET_ROOT", "/data/shared_folder")))
)
"""Root directory containing the C108 USD asset hierarchy."""

_DEFAULT_ENV_ASSET_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "data", "c108_battery", "env"))

C108_ENV_ASSET_ROOT = os.path.abspath(
    os.path.expandvars(os.path.expanduser(os.environ.get("C108_ENV_ASSET_ROOT", _DEFAULT_ENV_ASSET_ROOT)))
)
"""Root directory containing the shared C108 USD assets shipped with this repository."""

_DEFAULT_MOVE_BATTERY_ASSET_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, "data", "c108_battery", "move_battery_assets")
)

C108_MOVE_BATTERY_ASSET_ROOT = os.path.abspath(
    os.path.expandvars(
        os.path.expanduser(os.environ.get("C108_MOVE_BATTERY_ASSET_ROOT", _DEFAULT_MOVE_BATTERY_ASSET_ROOT))
    )
)
"""Root directory containing the move-battery USD assets shipped with this repository."""


def c108_asset_path(relative_path: str) -> str:
    """Return an absolute path below :data:`C108_ASSET_ROOT`."""

    return os.path.join(C108_ASSET_ROOT, relative_path)


def c108_env_asset_path(relative_path: str) -> str:
    """Return an absolute path below :data:`C108_ENV_ASSET_ROOT`."""

    return os.path.join(C108_ENV_ASSET_ROOT, relative_path)


def c108_move_battery_asset_path(relative_path: str) -> str:
    """Return an absolute path below :data:`C108_MOVE_BATTERY_ASSET_ROOT`."""

    return os.path.join(C108_MOVE_BATTERY_ASSET_ROOT, relative_path)
