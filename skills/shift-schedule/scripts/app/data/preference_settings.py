"""Which kinds of wishes are asked for and used."""
from __future__ import annotations

from typing import Any


DEFAULT_PREFERENCE_SETTINGS: dict[str, bool] = {
    "timePreferences": True,
    "timeOfDayDetail": True,
    "jobPreferences": True,
    "coworkerPreferences": True,
}


def default_preference_settings() -> dict[str, bool]:
    return dict(DEFAULT_PREFERENCE_SETTINGS)


def normalize_preference_settings(value: Any) -> dict[str, bool]:
    settings = default_preference_settings()
    if not isinstance(value, dict):
        return settings

    for key in DEFAULT_PREFERENCE_SETTINGS:
        if isinstance(value.get(key), bool):
            settings[key] = bool(value[key])
    return settings


def time_preferences_enabled(settings: dict[str, bool]) -> bool:
    return bool(settings.get("timePreferences"))


def time_of_day_detail_enabled(settings: dict[str, bool]) -> bool:
    return time_preferences_enabled(settings) and bool(settings.get("timeOfDayDetail"))


def job_preferences_enabled(settings: dict[str, bool]) -> bool:
    return bool(settings.get("jobPreferences"))


def coworker_preferences_enabled(settings: dict[str, bool], show_coworker_names: bool) -> bool:
    return bool(settings.get("coworkerPreferences")) and show_coworker_names
