"""Stage 1 - deterministic red-flag keyword & rule engine (project plan, Section 8.2).

Runs on every patient message, OCR/report text and the extracted symptom list *before* any
ML or LLM step. Any match sends the patient straight to the emergency workflow (Module 03),
so clear emergencies never depend on model output.

A rule matches when every one of its groups matches (AND); a group matches when any of its
phrases is found (OR). Phrases are English, Hindi (Devanagari + common romanised forms) and Punjabi.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.ai.textnorm import find_unnegated, normalize, term_regex

CRITICAL = 1   # ESI 1: needs immediate life-saving help
HIGH_RISK = 2  # ESI 2: high-risk situation, must not wait

BREATH = ["breathless", "breathlessness", "short of breath", "shortness of breath", "difficulty breathing",
          "trouble breathing", "hard to breathe", "breathing problem", "saans phool", "सांस फूल", "साँस फूल",
          "सांस लेने में तकलीफ", "साँस लेने में तकलीफ", "ਸਾਹ ਚੜ੍ਹ", "ਸਾਹ ਲੈਣ ਵਿੱਚ ਤਕਲੀਫ"]
CHEST_PAIN = ["chest pain", "pain in chest", "pain in my chest", "chest tightness", "tight chest", "chest pressure",
              "pressure in my chest", "pressure in chest", "pressure on my chest", "tightness in my chest",
              "tightness in chest", "chest heaviness", "heaviness in chest", "heaviness in my chest", "heavy chest",
              "seene mein bhaari", "seene me bhari", "seene mein jakdan", "सीने में भारीपन", "छाती में भारीपन",
              "सीने में जकड़न", "ਛਾਤੀ ਵਿੱਚ ਭਾਰੀਪਨ",
              "heart pain", "seene mein dard", "seene me dard", "सीने में दर्द", "छाती में दर्द", "ਛਾਤੀ ਵਿੱਚ ਦਰਦ",
              "ਛਾਤੀ ਵਿਚ ਦਰਦ", "ਸੀਨੇ ਵਿੱਚ ਦਰਦ"]


@dataclass(frozen=True)
class Rule:
    id: str
    label: str
    level: int
    department: str
    groups: tuple[tuple[str, ...], ...]
    first_aid: str = ""
    symptom_ids: tuple[str, ...] = ()   # alternatively triggered by these extracted symptom ids (all required)


def _r(id, label, level, dept, *groups, first_aid="", symptom_ids=()):
    return Rule(id, label, level, dept, tuple(tuple(g) for g in groups), first_aid, tuple(symptom_ids))


RULES: list[Rule] = [
    # ---- ESI 1: immediate life-saving intervention ------------------------------------------
    _r("unconscious", "Unconscious or not responding", CRITICAL, "GENMED",
       ["unconscious", "not responding", "unresponsive", "not waking up", "won't wake up", "cannot wake",
        "can't wake", "fainted and not", "coma", "behosh", "बेहोश", "होश नहीं", "ਬੇਹੋਸ਼", "ਹੋਸ਼ ਨਹੀਂ"],
       first_aid="Unconscious but breathing", symptom_ids=("coma",)),
    _r("not_breathing", "Not breathing / no pulse", CRITICAL, "GENMED",
       ["not breathing", "stopped breathing", "no pulse", "no heartbeat", "cardiac arrest", "heart stopped",
        "सांस नहीं ले रहा", "सांस नहीं ले रही", "साँस नहीं ले रहा", "ਸਾਹ ਨਹੀਂ ਲੈ ਰਿਹਾ", "ਸਾਹ ਨਹੀਂ ਲੈ ਰਹੀ"],
       first_aid="Not breathing"),
    _r("cannot_breathe", "Severe breathing difficulty", CRITICAL, "PULMO",
       ["can't breathe", "cannot breathe", "can not breathe", "unable to breathe", "not able to breathe", "choking",
        "gasping", "lips turning blue", "blue lips", "saans nahi aa", "सांस नहीं आ", "साँस नहीं आ", "दम घुट",
        "ਸਾਹ ਨਹੀਂ ਆ"],
       first_aid="Severe breathing difficulty"),
    _r("severe_bleeding", "Severe bleeding", CRITICAL, "SURG",
       ["severe bleeding", "heavy bleeding", "bleeding heavily", "bleeding a lot", "bleeding won't stop",
        "bleeding will not stop", "bleeding not stopping", "blood won't stop", "lot of blood", "बहुत खून",
        "खून बंद नहीं", "खून नहीं रुक", "ਬਹੁਤ ਖੂਨ", "ਖੂਨ ਬੰਦ ਨਹੀਂ", "ਖੂਨ ਨਹੀਂ ਰੁਕ"],
       first_aid="Severe bleeding"),
    _r("anaphylaxis", "Swelling of lips, tongue or throat (severe allergy)", CRITICAL, "GENMED",
       ["swollen lips", "swollen lip", "lip swelling", "lips swelling", "swelling of lips", "swelling of the lips",
        "lips are swelling", "swollen tongue", "tongue swelling", "swelling of tongue", "tongue is swelling",
        "throat swelling", "swelling in throat", "throat is closing", "throat closing", "throat is swelling",
        "होंठ सूज", "जीभ सूज", "गला सूज", "गले में सूजन", "ਬੁੱਲ੍ਹ ਸੁੱਜ", "ਜੀਭ ਸੁੱਜ", "ਗਲਾ ਸੁੱਜ"],
       first_aid="Severe breathing difficulty"),
    _r("seizure_ongoing", "Seizure that is not stopping", CRITICAL, "NEURO",
       ["seizure", "fits", "convulsion", "convulsing", "दौरा", "मिर्गी", "ਦੌਰਾ", "ਮਿਰਗੀ"],
       ["not stopping", "won't stop", "will not stop", "continuous", "keeps coming", "more than 5 minutes",
        "नहीं रुक", "ਨਹੀਂ ਰੁਕ"],
       first_aid="Seizure (fits)"),

    # ---- ESI 2: high-risk situations ---------------------------------------------------------
    _r("chest_pain_breath", "Chest pain with breathlessness", HIGH_RISK, "CARDIO", CHEST_PAIN, BREATH,
       first_aid="Chest pain (possible heart attack)", symptom_ids=("chest_pain", "breathlessness")),
    _r("chest_pain_cardiac", "Chest pain with sweating or pain spreading to arm/jaw", HIGH_RISK, "CARDIO", CHEST_PAIN,
       ["sweating", "sweaty", "cold sweat", "left arm", "arm pain", "jaw", "pasina", "पसीना", "बाएं हाथ", "ਪਸੀਨਾ",
        "ਖੱਬੀ ਬਾਂਹ"],
       first_aid="Chest pain (possible heart attack)", symptom_ids=("chest_pain", "sweating")),
    _r("chest_pain", "Chest pain", HIGH_RISK, "CARDIO", CHEST_PAIN,
       first_aid="Chest pain (possible heart attack)", symptom_ids=("chest_pain",)),
    _r("stroke", "Stroke signs (face droop, one-sided weakness, slurred speech)", HIGH_RISK, "NEURO",
       ["face drooping", "face droop", "drooping face", "face is drooping", "mouth drooping", "slurred speech",
        "speech is slurred", "can't speak properly", "cannot speak properly", "weakness on one side",
        "one side weakness", "one side of body", "one side of my body", "one-sided weakness", "numb on one side",
        "can't move my arm", "cannot move my arm", "can't move my leg", "cannot move my leg", "paralysis",
        "paralysed", "paralyzed", "stroke", "lakwa", "लकवा", "मुंह टेढ़ा", "मुँह टेढ़ा", "जुबान लड़खड़ा",
        "एक तरफ कमजोरी", "ਅਧਰੰਗ", "ਲਕਵਾ", "ਮੂੰਹ ਟੇਢਾ", "ਇੱਕ ਪਾਸੇ ਕਮਜ਼ੋਰੀ"],
       first_aid="Stroke signs (BE-FAST)", symptom_ids=("weakness_of_one_body_side",)),
    _r("slurred_speech", "Slurred speech", HIGH_RISK, "NEURO", ["slurred"],
       first_aid="Stroke signs (BE-FAST)", symptom_ids=("slurred_speech",)),
    _r("thunderclap_headache", "Sudden severe ('worst ever') headache", HIGH_RISK, "NEURO",
       ["worst headache", "worst ever headache", "sudden severe headache", "thunderclap", "headache like never before",
        "अचानक तेज़ सिरदर्द", "अचानक तेज सिरदर्द", "ਅਚਾਨਕ ਤੇਜ਼ ਸਿਰਦਰਦ"]),
    _r("meningitis_signs", "Fever with stiff neck or confusion", HIGH_RISK, "NEURO",
       ["fever", "bukhar", "बुखार", "ਬੁਖਾਰ", "ਬੁਖ਼ਾਰ"],
       ["stiff neck", "neck stiffness", "confused", "confusion", "drowsy", "not making sense", "गर्दन अकड़",
        "भ्रम", "ਗਰਦਨ ਆਕੜ"],
       symptom_ids=("high_fever", "altered_sensorium")),
    _r("altered_sensorium", "Confusion or reduced alertness", HIGH_RISK, "NEURO",
       ["disoriented", "very confused", "suddenly confused", "not recognising", "not recognizing", "altered sensorium",
        "बेसुध", "ਬੇਸੁਧ"],
       symptom_ids=("altered_sensorium",)),
    _r("gi_bleed", "Vomiting blood or black / bloody stools", HIGH_RISK, "GASTRO",
       ["vomiting blood", "vomited blood", "blood in vomit", "blood vomit", "black stool", "black stools",
        "tarry stool", "tarry stools", "black tarry", "khoon ki ulti", "खून की उल्टी", "काला मल", "ਖੂਨ ਦੀ ਉਲਟੀ", "ਕਾਲਾ ਮਲ"],
       symptom_ids=("stomach_bleeding",)),
    _r("coughing_blood", "Coughing up blood", HIGH_RISK, "PULMO",
       ["coughing blood", "coughing up blood", "blood in cough", "blood in sputum", "blood with cough",
        "खांसी में खून", "खाँसी में खून", "ਖੰਘ ਵਿੱਚ ਖੂਨ"],
       symptom_ids=("blood_in_sputum",)),
    _r("seizure", "Seizure / fits", HIGH_RISK, "NEURO",
       ["seizure", "fits", "convulsion", "मिर्गी का दौरा", "दौरा पड़", "ਦੌਰਾ ਪਿਆ", "ਮਿਰਗੀ"],
       first_aid="Seizure (fits)"),
    _r("fainting", "Fainting or collapse", HIGH_RISK, "CARDIO",
       ["fainted", "fainting", "passed out", "collapsed", "blacked out", "chakkar aakar gir", "चक्कर आकर गिर",
        "ਚੱਕਰ ਆ ਕੇ ਡਿੱਗ"],
       first_aid="Unconscious but breathing"),
    _r("self_harm", "Thoughts of suicide or self-harm", HIGH_RISK, "GENMED",
       ["suicide", "suicidal", "kill myself", "killing myself", "end my life", "ending my life", "take my own life",
        "want to die", "wish i was dead", "wish i were dead", "better off dead", "don't want to live",
        "dont want to live", "no reason to live", "end it all", "self harm", "self-harm", "hurt myself",
        "harm myself", "cut myself", "marne ka mann", "marne ka man", "mar jana chahta", "mar jaana chahta",
        "mar jana chahti", "mar jaana chahti", "jeena nahi chahta", "jeena nahi chahti", "jina nahi chahta",
        "khudkushi", "aatmhatya", "suicide kar",
        "आत्महत्या", "खुदकुशी", "मरना चाहता", "मरना चाहती", "मरने का मन", "जीना नहीं चाहता", "जीना नहीं चाहती",
        "ਖੁਦਕੁਸ਼ੀ", "ਆਤਮਹੱਤਿਆ", "ਮਰਨਾ ਚਾਹੁੰਦਾ", "ਮਰਨਾ ਚਾਹੁੰਦੀ", "ਮਰਨ ਨੂੰ ਜੀ", "ਜੀਣਾ ਨਹੀਂ ਚਾਹੁੰਦਾ",
        "ਜੀਣਾ ਨਹੀਂ ਚਾਹੁੰਦੀ"]),
    _r("poisoning", "Poisoning or overdose", HIGH_RISK, "GENMED",
       ["swallowed poison", "drank poison", "took poison", "consumed poison", "ate poison", "rat poison",
        "pesticide", "insecticide", "overdose", "took too many tablets", "too many pills", "ज़हर खा", "जहर खा",
        "ज़हर पी", "जहर पी", "ਜ਼ਹਿਰ ਖਾ", "ਜ਼ਹਿਰ ਪੀ"],
       first_aid="Poisoning or overdose"),
    _r("snake_bite", "Snake bite", HIGH_RISK, "GENMED",
       ["snake bite", "snakebite", "bitten by a snake", "bitten by snake", "सांप ने काट", "साँप ने काट", "ਸੱਪ ਨੇ ਡੰਗ"],
       first_aid="Snake bite"),
    _r("severe_burn", "Serious burn", HIGH_RISK, "SURG",
       ["burn", "burnt", "burned", "जल गया", "जल गई", "ਸੜ ਗਿਆ", "ਸੜ ਗਈ"],
       ["severe", "large", "big", "face", "whole", "acid", "electric", "बहुत", "चेहरा", "ਬਹੁਤ", "ਚਿਹਰਾ"],
       first_aid="Burns"),
    _r("head_injury", "Head injury or serious accident", HIGH_RISK, "SURG",
       ["head injury", "hit my head", "hit his head", "hit her head", "road accident", "accident", "सिर पर चोट",
        "दुर्घटना", "एक्सीडेंट", "ਸਿਰ ਤੇ ਸੱਟ", "ਹਾਦਸਾ", "ਐਕਸੀਡੈਂਟ"],
       first_aid="Severe bleeding"),
    _r("pregnancy_bleeding", "Pregnancy with bleeding or severe pain", HIGH_RISK, "GYN",
       ["pregnant", "pregnancy", "गर्भवती", "प्रेगनेंट", "ਗਰਭਵਤੀ"],
       ["bleeding", "severe pain", "water broke", "fits", "खून", "तेज़ दर्द", "ਖੂਨ"]),
    _r("infant_fever", "Fever in a baby or infant", HIGH_RISK, "PAED",
       ["newborn", "infant", "baby", "month old", "months old", "mahine ka", "mahine ki", "mahine ke", "शिशु",
        "नवजात", "महीने का", "महीने की", "महीने के", "ਨਵਜੰਮਿਆ", "ਬੱਚਾ", "ਮਹੀਨੇ ਦਾ", "ਮਹੀਨੇ ਦੀ"],
       ["fever", "बुखार", "ਬੁਖਾਰ"]),
    _r("severe_abdominal_pain", "Sudden severe abdominal pain", HIGH_RISK, "SURG",
       ["severe abdominal pain", "severe stomach pain", "unbearable stomach pain", "unbearable abdominal pain",
        "pet mein bahut tez dard", "पेट में बहुत तेज़ दर्द", "पेट में बहुत तेज दर्द", "ਪੇਟ ਵਿੱਚ ਬਹੁਤ ਤੇਜ਼ ਦਰਦ"]),
    _r("liver_failure", "Signs of acute liver failure", HIGH_RISK, "GASTRO", ["acute liver failure"],
       symptom_ids=("acute_liver_failure",)),
]

_COMPILED = [[[term_regex(p) for p in group] for group in rule.groups] for rule in RULES]


@dataclass
class RedFlagMatch:
    rule_id: str
    label: str
    level: int
    department: str
    evidence: str
    first_aid: str = ""


@dataclass
class RedFlagResult:
    matches: list[RedFlagMatch] = field(default_factory=list)

    @property
    def triggered(self) -> bool:
        return bool(self.matches)

    @property
    def level(self) -> int | None:
        return min((m.level for m in self.matches), default=None)

    @property
    def department(self) -> str | None:
        if not self.matches:
            return None
        return sorted(self.matches, key=lambda m: m.level)[0].department

    def to_dict(self) -> dict:
        return {"triggered": self.triggered, "level": self.level, "department": self.department,
                "matches": [m.__dict__ for m in self.matches]}


def check(text: str = "", symptom_ids: list[str] | tuple[str, ...] = ()) -> RedFlagResult:
    """Run every rule on the text and the extracted symptom ids."""
    norm = normalize(text)
    present = set(symptom_ids)
    result = RedFlagResult()
    seen_labels = set()
    for rule, groups in zip(RULES, _COMPILED):
        evidence = None
        if norm and groups:
            parts = []
            for alternatives in groups:
                hit = next((m for m in (find_unnegated(p, norm) for p in alternatives) if m), None)
                if hit is None:
                    parts = None
                    break
                parts.append(hit.group(0))
            if parts:
                evidence = " + ".join(parts)
        if evidence is None and rule.symptom_ids and set(rule.symptom_ids) <= present:
            evidence = " + ".join(s.replace("_", " ") for s in rule.symptom_ids)
        if evidence is not None and rule.label not in seen_labels:
            seen_labels.add(rule.label)
            result.matches.append(RedFlagMatch(rule.id, rule.label, rule.level, rule.department, evidence,
                                               rule.first_aid))
    # Keep the output short: a specific chest-pain rule makes the generic one redundant.
    ids = {m.rule_id for m in result.matches}
    if ids & {"chest_pain_breath", "chest_pain_cardiac"}:
        result.matches = [m for m in result.matches if m.rule_id != "chest_pain"]
    if "seizure_ongoing" in ids:
        result.matches = [m for m in result.matches if m.rule_id != "seizure"]
    result.matches.sort(key=lambda m: m.level)
    return result


def rule_list() -> list[dict]:
    """For documentation / the final report: every rule and its trigger level."""
    return [{"id": r.id, "label": r.label, "esi_level": r.level, "department": r.department,
             "phrases": [list(g) for g in r.groups], "symptom_ids": list(r.symptom_ids)} for r in RULES]
