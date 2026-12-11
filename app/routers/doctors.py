from __future__ import annotations

from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.database import get_db
from app.models import Department, Doctor
from app.schemas import DepartmentOut, DoctorOut, SlotOut

router = APIRouter(prefix="/api", tags=["Doctors & departments"])
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def clinic_now() -> datetime:
    return datetime.now(ZoneInfo(settings.clinic_timezone))


def parse_day(day: Optional[str]) -> Optional[int]:
    if day is None or day == "" or day == "any":
        return None
    if day == "today":
        return clinic_now().weekday()
    if day.isdigit() and 0 <= int(day) <= 6:
        return int(day)
    names = [d.lower() for d in DAYS]
    if day.lower() in names:
        return names.index(day.lower())
    raise HTTPException(422, "day must be 0-6, a weekday name, 'today' or 'any'")


def to_out(doc: Doctor, day: Optional[int], counts: dict[int, int]) -> DoctorOut:
    now = clinic_now()
    hhmm = now.strftime("%H:%M")
    available_now = (not doc.on_leave) and any(
        s.day_of_week == now.weekday() and s.start_time <= hhmm < s.end_time for s in doc.slots)
    slots = [SlotOut(day_of_week=s.day_of_week, day=DAYS[s.day_of_week], start_time=s.start_time,
                     end_time=s.end_time) for s in doc.slots]
    dept = DepartmentOut.model_validate(doc.department)
    dept.doctor_count = counts.get(doc.department_id, 0)
    return DoctorOut(
        id=doc.id, name=doc.name, department=dept, qualification=doc.qualification,
        experience_years=doc.experience_years, languages=doc.languages.split(","), room=doc.room,
        consultation_fee=doc.consultation_fee, on_leave=doc.on_leave,
        available_days=[DAYS[d] for d in sorted({s.day_of_week for s in doc.slots})],
        slots=slots,
        available_on_selected_day=None if day is None else
        (not doc.on_leave and any(s.day_of_week == day for s in doc.slots)),
        available_now=available_now)


def dept_counts(db: Session) -> dict[int, int]:
    return dict(db.execute(select(Doctor.department_id, func.count(Doctor.id)).group_by(Doctor.department_id)).all())


@router.get("/departments", response_model=list[DepartmentOut], summary="All departments with doctor counts")
def departments(db: Session = Depends(get_db)):
    counts = dept_counts(db)
    out = []
    for d in db.scalars(select(Department).order_by(Department.name)):
        item = DepartmentOut.model_validate(d)
        item.doctor_count = counts.get(d.id, 0)
        out.append(item)
    return out


@router.get("/doctors", response_model=list[DoctorOut], summary="Doctors filtered by department and day")
def doctors(
    department: Optional[str] = Query(None, description="Department code, e.g. CARDIO"),
    day: Optional[str] = Query(None, description="0-6 (Mon-Sun), weekday name, 'today' or 'any'"),
    language: Optional[str] = Query(None, description="en, hi or pa"),
    q: Optional[str] = Query(None, max_length=60, description="Search by doctor name"),
    db: Session = Depends(get_db),
):
    day_idx = parse_day(day)
    stmt = select(Doctor).options(selectinload(Doctor.slots), selectinload(Doctor.department)).join(Department)
    if department:
        stmt = stmt.where(Department.code == department.upper())
    if q:
        stmt = stmt.where(Doctor.name.ilike(f"%{q.strip()}%"))
    docs = db.scalars(stmt.order_by(Department.name, Doctor.name)).unique().all()
    if language:
        docs = [d for d in docs if language in d.languages.split(",")]
    counts = dept_counts(db)
    result = [to_out(d, day_idx, counts) for d in docs]
    if day_idx is not None:
        result = [r for r in result if r.available_on_selected_day]
    return result


@router.get("/doctors/{doctor_id}", response_model=DoctorOut, summary="One doctor's profile and weekly schedule")
def doctor(doctor_id: int, db: Session = Depends(get_db)):
    doc = db.get(Doctor, doctor_id)
    if doc is None:
        raise HTTPException(404, "Doctor not found")
    return to_out(doc, None, dept_counts(db))
