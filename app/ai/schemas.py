"""Pydantic schemas for the assistant: the structured case (Stage 2) and the triage output (Stage 3).

Every AI output is validated against these models; anything that fails validation is discarded and the
system falls back to the safer path.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Lang = Literal["en", "hi", "pa"]
DEPARTMENTS = ("GENMED", "CARDIO", "NEURO", "DERM", "GASTRO", "PULMO", "ENDO", "ORTHO", "INFECT", "ENT", "URO",
               "SURG", "PAED", "GYN")


class CaseState(BaseModel):
    """The structured case the Stage 2 agent fills in over the conversation."""
    chief_complaint: Optional[str] = None
    symptoms: list[str] = Field(default_factory=list)          # model symptom ids
    denied: list[str] = Field(default_factory=list)            # symptoms the patient said they do not have
    onset_days: Optional[float] = None
    onset_text: Optional[str] = None
    severity: Optional[int] = Field(default=None, ge=1, le=10)
    age_years: Optional[int] = None
    report_findings: list[dict] = Field(default_factory=list)
    report_text: Optional[str] = None                          # masked report text (first part)
    notes: list[str] = Field(default_factory=list)             # masked patient messages
    followup_turns: int = 0
    prompts: int = 0                                           # times we asked for symptoms (no case yet)
    asked: list[str] = Field(default_factory=list)
    offered: list[str] = Field(default_factory=list)           # symptoms offered in the last follow-up question
    last_condition: Optional[str] = None                       # top condition of the last result (for Q&A)
    last_result: Optional[dict] = None                         # short summary of the last result (for follow-up Q&A)
    stage: Literal["collecting", "complete"] = "collecting"
    language: Lang = "en"


class LLMCase(BaseModel):
    """What the LLM may return in Stage 2; validated before merging into CaseState."""
    chief_complaint: Optional[str] = Field(default=None, max_length=200)
    symptoms: list[str] = Field(default_factory=list, max_length=30)
    onset_days: Optional[float] = Field(default=None, ge=0, le=3650)
    severity: Optional[int] = Field(default=None, ge=1, le=10)

    @field_validator("symptoms")
    @classmethod
    def _ids(cls, v: list[str]) -> list[str]:
        return [s.strip().lower().replace(" ", "_") for s in v if isinstance(s, str)]


class LLMTriage(BaseModel):
    """What the LLM may return in Stage 3."""
    esi_level: int = Field(ge=1, le=5)
    department_code: str
    rationale: str = Field(max_length=800)
    answer: str = Field(max_length=2500)
    precautions: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("department_code")
    @classmethod
    def _dept(cls, v: str) -> str:
        v = v.strip().upper()
        if v not in DEPARTMENTS:
            raise ValueError("unknown department")
        return v


class Condition(BaseModel):
    disease: str
    probability: float
    department_code: str
    urgency_hint: int


class TriageResult(BaseModel):
    """Stage 3 output (JSON schema: urgency level 1-5, department, safe rationale)."""
    esi_level: int = Field(ge=1, le=5)
    category: Literal["high_risk", "needs_consultation", "routine"]
    department_code: str
    rationale: list[str]
    conditions: list[Condition] = Field(default_factory=list)
    precautions: list[str] = Field(default_factory=list)
    disease_info: Optional[dict] = None
    answer: Optional[str] = None            # LLM-written explanation (if an LLM is configured)
    sources: list[dict] = Field(default_factory=list)
    emergency: bool = False
    low_confidence: bool = False
    fallback: bool = False                  # true when a stage failed and the safe default was used
    model_version: str = ""
    llm_model: str = "none"
    trigger_source: Literal["rule_engine", "esi_classification", "report_critical_value", "fallback"] = \
        "esi_classification"
    red_flags: list[dict] = Field(default_factory=list)
    first_aid: Optional[dict] = None


class Option(BaseModel):
    value: str
    label: str


class Reply(BaseModel):
    kind: Literal["question", "result", "emergency", "info", "report", "message"]
    text: str
    options: list[Option] = Field(default_factory=list)
    multi: bool = False
    input: Optional[Literal["symptoms", "onset_severity", "pick_symptoms", "free"]] = None
    triage: Optional[TriageResult] = None
    info: Optional[dict] = None
    report: Optional[dict] = None
    sources: list[dict] = Field(default_factory=list)
    stage: Literal["collecting", "complete"] = "collecting"
    doctors: list[dict] = Field(default_factory=list)          # in-app doctors of the recommended department
    emergency_event_id: Optional[str] = None
