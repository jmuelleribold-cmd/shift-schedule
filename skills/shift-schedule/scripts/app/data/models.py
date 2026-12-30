"""The tables the payload builder reads. The skill keeps no database: shiftskill/payload.py fills
these in memory from the project file, once per solve."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from data.db import Base
from data.preference_settings import default_preference_settings


class Employee(Base):
    __tablename__ = "employees"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    target_hours: Mapped[float | None] = mapped_column(Float, nullable=True)
    # A wanted number of shifts, not of hours.
    desired_shifts_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    desired_shifts_max: Mapped[int | None] = mapped_column(Integer, nullable=True)
    qualification_level: Mapped[str | None] = mapped_column(String, nullable=True)
    archived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class Job(Base):
    """Demand is seven rows (Monday to Sunday) of people per slot; dates can have a row of their own."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    is_unpleasant_job: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    auxiliary_task_type: Mapped[str | None] = mapped_column(String, nullable=True)
    authorized_person_ids: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    archived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    work_hours_mode: Mapped[str] = mapped_column(String, default="basic", nullable=False)
    work_hours_data: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    work_hours_custom_events: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    staffing_demand: Mapped[list[list[int]] | None] = mapped_column(JSON, nullable=True)
    staffing_demand_date_overrides: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    # The most people per slot; 0 means no limit.
    staffing_demand_max: Mapped[list[list[int]] | None] = mapped_column(JSON, nullable=True)
    staffing_demand_max_date_overrides: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class DemandGroup(Base):
    """People needed in total over several jobs, on top of what each job needs."""

    __tablename__ = "demand_groups"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    job_ids: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    staffing_demand: Mapped[list[list[int]] | None] = mapped_column(JSON, nullable=True)
    staffing_demand_date_overrides: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    staffing_demand_max: Mapped[list[list[int]] | None] = mapped_column(JSON, nullable=True)
    staffing_demand_max_date_overrides: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    archived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class StaffingRelation(Base):
    """A rule between the head counts of jobs, such as "at least as many waiters as barkeepers"."""

    __tablename__ = "staffing_relations"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    left_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    op: Mapped[str] = mapped_column(String, nullable=False, default=">=")
    right_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    offset: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    scope_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    applies_when: Mapped[str] = mapped_column(String, nullable=False, default="always")
    strength: Mapped[str] = mapped_column(String, nullable=False, default="hard")
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    archived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class AccountSettings(Base):
    """The rules and the shifts that are fixed from the start."""

    __tablename__ = "account_settings"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str] = mapped_column(String, nullable=False)
    rule_data: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    special_fairness_dates: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    pre_assignments: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    preference_settings: Mapped[dict[str, Any]] = mapped_column(JSON, default=default_preference_settings, nullable=False)
    custom_preference_questions: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)


class PlanningPeriod(Base):
    """The days to plan, both ends included."""

    __tablename__ = "planning_periods"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    account_id: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    month: Mapped[int] = mapped_column(Integer, nullable=False)
    start_date: Mapped[str | None] = mapped_column(String, nullable=True)
    end_date: Mapped[str | None] = mapped_column(String, nullable=True)
    show_coworker_names: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class Availability(Base):
    """When somebody can work: seven weekday rows ("basic") or windows on real dates ("custom")."""

    __tablename__ = "availabilities"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    employee_id: Mapped[str] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"), nullable=False)
    availability_mode: Mapped[str] = mapped_column(String, default="basic", nullable=False)
    availability: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    custom_events: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    time_preferences: Mapped[list[list[int]] | None] = mapped_column(JSON, nullable=True)
    time_preferences_date_overrides: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    day_preferences: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    use_default_preference_curve: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    preferred_job_ids: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    preferred_coworker_ids: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    custom_preference_answers: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    extra_hours_wanted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shift_length_preference: Mapped[str | None] = mapped_column(String, nullable=True)


class PublishedSchedule(Base):
    """The schedule of an earlier period. The next one respects its last shifts."""

    __tablename__ = "published_schedules"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    planning_period_id: Mapped[str] = mapped_column(ForeignKey("planning_periods.id", ondelete="CASCADE"), nullable=False)
    payload_sent: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    results: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    selected_result_name: Mapped[str | None] = mapped_column(String, nullable=True)
    owner_schedule: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    entity_ids: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
