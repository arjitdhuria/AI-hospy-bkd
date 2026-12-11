"""Creates tables and loads demo departments and doctors (fictional) on first run."""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import Base, SessionLocal, engine
from app.models import Department, Doctor, DoctorAvailability

DEPARTMENTS = [
    ("GENMED", "General Medicine", "Fever, infections, allergies and everyday health problems."),
    ("CARDIO", "Cardiology", "Heart and blood-pressure conditions."),
    ("NEURO", "Neurology", "Brain, nerves, headaches, stroke and paralysis."),
    ("DERM", "Dermatology", "Skin, hair and nail conditions."),
    ("GASTRO", "Gastroenterology & Hepatology", "Stomach, intestines, liver and jaundice."),
    ("PULMO", "Pulmonology", "Lungs, asthma, tuberculosis and breathing problems."),
    ("ENDO", "Endocrinology", "Diabetes, thyroid and hormone disorders."),
    ("ORTHO", "Orthopaedics", "Bones, joints, back and neck pain."),
    ("INFECT", "Infectious Diseases", "Malaria, dengue, typhoid, HIV and other infections."),
    ("ENT", "ENT", "Ear, nose, throat and vertigo."),
    ("URO", "Urology", "Kidney, bladder and urinary problems."),
    ("SURG", "General Surgery", "Piles, varicose veins, hernia and surgical care."),
    ("PAED", "Paediatrics", "Health care for infants and children."),
    ("GYN", "Obstetrics & Gynaecology", "Women's health, pregnancy and childbirth."),
]

M, T, W, TH, F, SA, SU = range(7)
# name, dept, qualification, years, languages, room, fee, [(days, start, end)]
DOCTORS = [
    ("Dr. Harpreet Kaur", "GENMED", "MBBS, MD (Medicine)", 14, "en,hi,pa", "OPD-101", 400, [((M, T, W, TH, F), "09:00", "13:00"), ((SA,), "10:00", "12:00")]),
    ("Dr. Rohit Sharma", "GENMED", "MBBS, MD (Medicine)", 8, "en,hi", "OPD-102", 350, [((M, W, F), "14:00", "18:00"), ((SU,), "10:00", "13:00")]),
    ("Dr. Anjali Verma", "CARDIO", "MBBS, MD, DM (Cardiology)", 18, "en,hi", "C-201", 800, [((M, W, F), "10:00", "14:00")]),
    ("Dr. Gurpreet Singh Sandhu", "CARDIO", "MBBS, MD, DM (Cardiology)", 11, "en,hi,pa", "C-202", 750, [((T, TH, SA), "09:30", "13:30")]),
    ("Dr. Neha Bansal", "NEURO", "MBBS, MD, DM (Neurology)", 12, "en,hi", "N-301", 900, [((T, TH), "11:00", "16:00"), ((SA,), "09:00", "12:00")]),
    ("Dr. Vikram Malhotra", "NEURO", "MBBS, DNB (Neurology)", 9, "en,hi,pa", "N-302", 850, [((M, W, F), "15:00", "19:00")]),
    ("Dr. Simran Gill", "DERM", "MBBS, MD (Dermatology)", 7, "en,hi,pa", "D-110", 500, [((M, T, TH, F), "10:00", "14:00")]),
    ("Dr. Arjun Mehta", "DERM", "MBBS, DVD", 15, "en,hi", "D-111", 550, [((W, SA), "09:00", "13:00")]),
    ("Dr. Kavita Joshi", "GASTRO", "MBBS, MD, DM (Gastroenterology)", 16, "en,hi", "G-210", 800, [((M, W, F), "09:00", "12:30")]),
    ("Dr. Manpreet Dhillon", "GASTRO", "MBBS, MD, DM (Hepatology)", 10, "en,hi,pa", "G-211", 750, [((T, TH, SA), "14:00", "18:00")]),
    ("Dr. Sameer Khan", "PULMO", "MBBS, MD (Respiratory Medicine)", 13, "en,hi", "P-120", 600, [((M, T, W, TH, F), "11:00", "15:00")]),
    ("Dr. Ritu Aggarwal", "ENDO", "MBBS, MD, DM (Endocrinology)", 12, "en,hi", "E-220", 700, [((M, TH), "09:00", "13:00"), ((SA,), "14:00", "17:00")]),
    ("Dr. Jaspreet Brar", "ENDO", "MBBS, DNB (Endocrinology)", 6, "en,hi,pa", "E-221", 600, [((T, W, F), "15:00", "19:00")]),
    ("Dr. Rajesh Kumar", "ORTHO", "MBBS, MS (Orthopaedics)", 20, "en,hi,pa", "O-130", 650, [((M, W, F), "10:00", "14:00"), ((SA,), "10:00", "13:00")]),
    ("Dr. Pooja Saini", "ORTHO", "MBBS, DNB (Orthopaedics)", 8, "en,hi", "O-131", 600, [((T, TH), "09:00", "13:00")]),
    ("Dr. Amit Chauhan", "INFECT", "MBBS, MD (Infectious Diseases)", 11, "en,hi", "I-140", 600, [((M, T, W, TH, F, SA), "09:00", "12:00")]),
    ("Dr. Priya Nair", "ENT", "MBBS, MS (ENT)", 9, "en,hi", "ENT-150", 500, [((M, W, F), "14:00", "18:00"), ((SU,), "10:00", "12:00")]),
    ("Dr. Karan Bedi", "URO", "MBBS, MS, MCh (Urology)", 14, "en,hi,pa", "U-160", 800, [((T, TH, SA), "10:00", "14:00")]),
    ("Dr. Navdeep Grewal", "SURG", "MBBS, MS (General Surgery)", 17, "en,hi,pa", "S-170", 700, [((M, T, TH), "09:00", "13:00")]),
    ("Dr. Sunita Rao", "SURG", "MBBS, MS (General Surgery)", 10, "en,hi", "S-171", 650, [((W, F, SA), "14:00", "18:00")]),
    ("Dr. Meenakshi Iyer", "PAED", "MBBS, MD (Paediatrics)", 12, "en,hi", "PD-180", 500, [((M, T, W, TH, F), "09:30", "13:30")]),
    ("Dr. Balwinder Singh", "PAED", "MBBS, DCH", 22, "en,hi,pa", "PD-181", 450, [((SA, SU), "10:00", "14:00")]),
    ("Dr. Ritika Arora", "GYN", "MBBS, MS (Obstetrics & Gynaecology)", 15, "en,hi,pa", "GY-190", 700, [((M, W, F), "10:00", "14:00")]),
    ("Dr. Shalini Gupta", "GYN", "MBBS, DGO", 9, "en,hi", "GY-191", 600, [((T, TH, SA), "15:00", "18:00")]),
]


def _upgrade_schema() -> None:
    """Adds columns introduced after the first release, so an existing database keeps working."""
    from sqlalchemy import inspect, text
    insp = inspect(engine)
    if "patients" in insp.get_table_names():
        if "email" not in {c["name"] for c in insp.get_columns("patients")}:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE patients ADD COLUMN email VARCHAR(254)"))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    _upgrade_schema()
    with SessionLocal() as db:
        seed(db)


def seed(db: Session) -> None:
    if db.scalar(select(func.count(Department.id))):
        return
    depts = {}
    for code, name, desc in DEPARTMENTS:
        depts[code] = Department(code=code, name=name, description=desc)
        db.add(depts[code])
    db.flush()
    for name, dept, qual, years, langs, room, fee, schedule in DOCTORS:
        doc = Doctor(name=name, department_id=depts[dept].id, qualification=qual, experience_years=years,
                     languages=langs, room=room, consultation_fee=fee)
        for days, start, end in schedule:
            for d in days:
                doc.slots.append(DoctorAvailability(day_of_week=d, start_time=start, end_time=end))
        db.add(doc)
    db.commit()
