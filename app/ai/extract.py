"""Rule-based case extraction used by the Stage 2 agent (works offline, no LLM needed).

Turns free text in English, Hindi or Punjabi into:
  * symptom ids from the trained model's vocabulary (e.g. "high_fever", "vomiting")
  * onset (how long ago the problem started), in days
  * severity on a 1-10 scale
When an LLM is configured, its extraction is merged with this one (union of symptoms).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.ai.textnorm import find_unnegated, normalize, term_regex

# Extra ways patients describe the model's symptoms. The symptom's own name ("skin rash") is always included.
SYNONYMS: dict[str, list[str]] = {
    "itching": ["itch", "itchy", "khujli", "खुजली", "ਖਾਰਸ਼", "ਖੁਜਲੀ"],
    "skin_rash": ["rash", "rashes", "red patches", "daane", "दाने", "चकत्ते", "ਧੱਫੜ", "ਦਾਣੇ"],
    "continuous_sneezing": ["sneezing", "sneeze", "chheenk", "छींक", "ਛਿੱਕ"],
    "shivering": ["shivering", "shaking with cold", "kaanpna", "कंपकंपी", "ਕਾਂਬਾ"],
    "chills": ["chills", "chill", "feeling cold", "thand lag", "ठंड लग", "ठंड लगना", "ਠੰਢ ਲੱਗ"],
    "joint_pain": ["joint pain", "joints pain", "pain in joints", "body joints", "jodon mein dard", "जोड़ों में दर्द",
                   "जोड़ों का दर्द", "ਜੋੜਾਂ ਵਿੱਚ ਦਰਦ", "ਜੋੜਾਂ ਦਾ ਦਰਦ"],
    "stomach_pain": ["stomach pain", "stomach ache", "stomachache", "tummy pain", "pet dard", "pet mein dard",
                     "पेट दर्द", "पेट में दर्द", "ਪੇਟ ਦਰਦ", "ਪੇਟ ਵਿੱਚ ਦਰਦ"],
    "acidity": ["acidity", "heartburn", "acid reflux", "sour burps", "jalan seene", "एसिडिटी", "खट्टी डकार", "ਤੇਜ਼ਾਬ"],
    "ulcers_on_tongue": ["mouth ulcer", "mouth ulcers", "tongue ulcer", "chhale", "छाले", "ਛਾਲੇ"],
    "vomiting": ["vomiting", "vomit", "vomited", "throwing up", "threw up", "ulti", "ultee", "उल्टी", "ਉਲਟੀ"],
    "burning_micturition": ["burning urination", "burning while urinating", "burning urine", "pain while urinating",
                            "painful urination", "peshab mein jalan", "पेशाब में जलन", "ਪਿਸ਼ਾਬ ਵਿੱਚ ਜਲਣ"],
    "fatigue": ["tired", "tiredness", "fatigue", "exhausted", "no energy", "thakan", "thakaan", "थकान", "थकावट",
                "ਥਕਾਵਟ", "ਥਕਾਨ"],
    "weight_gain": ["weight gain", "gaining weight", "put on weight", "वजन बढ़", "ਭਾਰ ਵਧ"],
    "anxiety": ["anxiety", "anxious", "nervous", "ghabrahat", "घबराहट", "ਘਬਰਾਹਟ"],
    "weight_loss": ["weight loss", "losing weight", "lost weight", "वजन कम", "वज़न कम", "ਭਾਰ ਘਟ"],
    "restlessness": ["restless", "restlessness", "बेचैनी", "ਬੇਚੈਨੀ"],
    "lethargy": ["lethargic", "lethargy", "sluggish", "सुस्ती", "ਸੁਸਤੀ"],
    "cough": ["cough", "coughing", "khansi", "khaansi", "खांसी", "खाँसी", "ਖੰਘ"],
    "high_fever": ["fever", "high fever", "temperature", "feverish", "bukhar", "bukhaar", "tez bukhar", "बुखार",
                   "तेज़ बुखार", "ਬੁਖਾਰ", "ਬੁਖ਼ਾਰ", "ਤੇਜ਼ ਬੁਖਾਰ"],
    "mild_fever": ["mild fever", "low grade fever", "slight fever", "halka bukhar", "हल्का बुखार", "ਹਲਕਾ ਬੁਖਾਰ"],
    "sunken_eyes": ["sunken eyes", "धंसी आंखें", "ਧੱਸੀਆਂ ਅੱਖਾਂ"],
    "breathlessness": ["breathless", "breathlessness", "short of breath", "shortness of breath", "difficulty breathing",
                       "breathing difficulty", "trouble breathing", "saans phoolna", "सांस फूल", "साँस फूल",
                       "सांस लेने में तकलीफ", "ਸਾਹ ਚੜ੍ਹ", "ਸਾਹ ਲੈਣ ਵਿੱਚ ਤਕਲੀਫ"],
    "sweating": ["sweating", "sweat", "sweaty", "pasina", "पसीना", "ਪਸੀਨਾ"],
    "dehydration": ["dehydrated", "dehydration", "very thirsty", "can't keep water down", "cannot keep water down",
                    "can't keep fluids down", "not passing urine", "very little urine", "sunken eyes", "पानी की कमी", "ਪਾਣੀ ਦੀ ਕਮੀ"],
    "indigestion": ["indigestion", "bloating", "gas problem", "बदहजमी", "अपच", "ਬਦਹਜ਼ਮੀ"],
    "headache": ["headache", "head ache", "head pain", "pain in head", "sir dard", "sar dard", "सिरदर्द", "सिर दर्द",
                 "सिर में दर्द", "ਸਿਰਦਰਦ", "ਸਿਰ ਦਰਦ", "ਸਿਰ ਵਿੱਚ ਦਰਦ"],
    "yellowish_skin": ["yellow skin", "skin is yellow", "skin yellow", "jaundice", "peeliya", "पीलिया", "ਪੀਲੀਆ"],
    "dark_urine": ["dark urine", "dark yellow urine", "brown urine", "गहरा पेशाब", "ਗੂੜ੍ਹਾ ਪਿਸ਼ਾਬ"],
    "nausea": ["nausea", "nauseous", "feel like vomiting", "feeling sick", "ji machlana", "जी मिचला", "मतली",
               "ਜੀ ਕੱਚਾ", "ਮਤਲੀ"],
    "loss_of_appetite": ["loss of appetite", "no appetite", "not hungry", "not feeling hungry", "bhookh nahi",
                         "भूख नहीं", "भूख कम", "ਭੁੱਖ ਨਹੀਂ", "ਭੁੱਖ ਘੱਟ"],
    "pain_behind_the_eyes": ["pain behind eyes", "pain behind the eyes", "eye pain", "आंखों के पीछे दर्द",
                             "ਅੱਖਾਂ ਪਿੱਛੇ ਦਰਦ"],
    "back_pain": ["back pain", "backache", "lower back pain", "kamar dard", "कमर दर्द", "पीठ दर्द", "ਕਮਰ ਦਰਦ",
                  "ਪਿੱਠ ਦਰਦ"],
    "constipation": ["constipation", "constipated", "kabz", "कब्ज", "ਕਬਜ਼"],
    "abdominal_pain": ["abdominal pain", "abdomen pain", "pain in abdomen", "lower abdomen pain"],
    "diarrhoea": ["diarrhoea", "diarrhea", "loose motion", "loose motions", "loose stools", "watery stool", "dast",
                  "दस्त", "पतले दस्त", "ਦਸਤ", "ਪਤਲੇ ਦਸਤ"],
    "yellowing_of_eyes": ["yellow eyes", "eyes are yellow", "yellowing of eyes", "पीली आंखें", "आंखें पीली",
                          "ਪੀਲੀਆਂ ਅੱਖਾਂ", "ਅੱਖਾਂ ਪੀਲੀਆਂ"],
    "swelling_of_stomach": ["swollen stomach", "stomach swelling", "pet phoolna", "पेट फूल", "ਪੇਟ ਫੁੱਲ"],
    "swelled_lymph_nodes": ["swollen glands", "swollen lymph nodes", "lumps in neck", "गिल्टी", "ਗਿਲਟੀ"],
    "malaise": ["malaise", "unwell", "not feeling well", "feeling weak", "weakness", "kamzori", "कमजोरी", "कमज़ोरी",
                "ਕਮਜ਼ੋਰੀ"],
    "blurred_and_distorted_vision": ["blurred vision", "blurry vision", "vision blurred", "धुंधला दिख",
                                     "ਧੁੰਦਲਾ ਦਿਖ"],
    "phlegm": ["phlegm", "mucus", "sputum", "balgam", "बलगम", "ਬਲਗਮ"],
    "throat_irritation": ["sore throat", "throat pain", "throat irritation", "gale mein dard", "गले में दर्द",
                          "गले में खराश", "ਗਲੇ ਵਿੱਚ ਦਰਦ", "ਗਲਾ ਖਰਾਬ"],
    "redness_of_eyes": ["red eyes", "eye redness", "आंखें लाल", "लाल आंखें", "ਅੱਖਾਂ ਲਾਲ"],
    "sinus_pressure": ["sinus", "sinus pressure", "face pressure"],
    "runny_nose": ["runny nose", "running nose", "nose running", "naak behna", "नाक बह", "ਨੱਕ ਵਗ"],
    "congestion": ["blocked nose", "stuffy nose", "nasal congestion", "naak band", "नाक बंद", "ਨੱਕ ਬੰਦ"],
    "chest_pain": ["chest pain", "pain in chest", "pain in my chest", "chest tightness", "seene mein dard",
                   "सीने में दर्द", "छाती में दर्द", "ਛਾਤੀ ਵਿੱਚ ਦਰਦ", "ਸੀਨੇ ਵਿੱਚ ਦਰਦ"],
    "weakness_in_limbs": ["weak arms", "weak legs", "weakness in legs", "weakness in arms", "हाथ पैर में कमजोरी",
                          "ਹੱਥਾਂ ਪੈਰਾਂ ਵਿੱਚ ਕਮਜ਼ੋਰੀ"],
    "fast_heart_rate": ["fast heartbeat", "racing heart", "heart racing", "rapid heartbeat", "fast heart rate",
                        "दिल तेज़ धड़क", "दिल तेज धड़क", "ਦਿਲ ਤੇਜ਼ ਧੜਕ"],
    "pain_in_anal_region": ["anal pain", "pain in anus", "गुदा में दर्द"],
    "bloody_stool": ["blood in stool", "bloody stool", "blood in stools", "मल में खून", "ਮਲ ਵਿੱਚ ਖੂਨ"],
    "neck_pain": ["neck pain", "pain in neck", "gardan dard", "गर्दन दर्द", "गर्दन में दर्द", "ਗਰਦਨ ਦਰਦ"],
    "dizziness": ["dizzy", "dizziness", "lightheaded", "light headed", "chakkar", "चक्कर", "ਚੱਕਰ"],
    "cramps": ["cramps", "cramp", "muscle cramps", "ऐंठन", "ਕੜਵੱਲ"],
    "bruising": ["bruise", "bruises", "bruising", "नील पड़", "ਨੀਲ"],
    "obesity": ["obese", "obesity", "overweight", "मोटापा", "ਮੋਟਾਪਾ"],
    "swollen_legs": ["swollen legs", "leg swelling", "swollen feet", "feet swelling", "पैरों में सूजन", "ਪੈਰਾਂ ਵਿੱਚ ਸੋਜ"],
    "puffy_face_and_eyes": ["puffy face", "puffy eyes", "swollen face", "चेहरे पर सूजन", "ਚਿਹਰੇ ਤੇ ਸੋਜ"],
    "enlarged_thyroid": ["thyroid swelling", "goitre", "goiter", "neck swelling", "घेंघा", "ਗਿੱਲੜ"],
    "brittle_nails": ["brittle nails", "nails break"],
    "excessive_hunger": ["very hungry", "always hungry", "excessive hunger", "बहुत भूख", "ਬਹੁਤ ਭੁੱਖ"],
    "slurred_speech": ["slurred speech", "slurring", "जुबान लड़खड़ा", "ਜ਼ੁਬਾਨ ਥਥਲਾ"],
    "knee_pain": ["knee pain", "pain in knee", "pain in knees", "ghutne mein dard", "घुटने में दर्द", "घुटनों में दर्द",
                  "ਗੋਡੇ ਵਿੱਚ ਦਰਦ", "ਗੋਡਿਆਂ ਵਿੱਚ ਦਰਦ"],
    "hip_joint_pain": ["hip pain", "कूल्हे में दर्द", "ਚੂਲੇ ਵਿੱਚ ਦਰਦ"],
    "muscle_weakness": ["muscle weakness", "weak muscles", "मांसपेशियों में कमजोरी"],
    "stiff_neck": ["stiff neck", "neck stiffness", "गर्दन अकड़", "ਗਰਦਨ ਆਕੜ"],
    "swelling_joints": ["swollen joints", "joint swelling", "जोड़ों में सूजन", "ਜੋੜਾਂ ਵਿੱਚ ਸੋਜ"],
    "movement_stiffness": ["stiffness", "stiff joints", "जकड़न", "ਆਕੜ"],
    "spinning_movements": ["spinning", "room spinning", "vertigo", "सिर घूम", "ਸਿਰ ਘੁੰਮ"],
    "loss_of_balance": ["loss of balance", "losing balance", "can't balance", "संतुलन", "ਸੰਤੁਲਨ"],
    "weakness_of_one_body_side": ["weakness on one side", "one side weakness", "one sided weakness",
                                  "एक तरफ कमजोरी", "ਇੱਕ ਪਾਸੇ ਕਮਜ਼ੋਰੀ"],
    "loss_of_smell": ["loss of smell", "can't smell", "cannot smell", "no smell", "गंध नहीं", "ਸੁਗੰਧ ਨਹੀਂ"],
    "bladder_discomfort": ["bladder pain", "bladder discomfort"],
    "foul_smell_ofurine": ["smelly urine", "foul smelling urine", "bad smell urine", "पेशाब में बदबू", "ਪਿਸ਼ਾਬ ਵਿੱਚ ਬਦਬੂ"],
    "continuous_feel_of_urine": ["frequent urination", "urge to urinate", "बार बार पेशाब", "ਵਾਰ ਵਾਰ ਪਿਸ਼ਾਬ"],
    "passage_of_gases": ["gas", "flatulence", "passing gas", "गैस", "ਗੈਸ"],
    "depression": ["depressed", "depression", "feeling low", "उदास", "ਉਦਾਸ"],
    "irritability": ["irritable", "irritability", "चिड़चिड़ा", "ਚਿੜਚਿੜਾ"],
    "muscle_pain": ["muscle pain", "body pain", "body ache", "body aches", "badan dard", "बदन दर्द", "शरीर में दर्द",
                    "ਸਰੀਰ ਦਰਦ", "ਸਰੀਰ ਵਿੱਚ ਦਰਦ"],
    "altered_sensorium": ["confused", "confusion", "disoriented"],
    "red_spots_over_body": ["red spots", "spots on body", "लाल दाने", "लाल धब्बे", "ਲਾਲ ਧੱਬੇ"],
    "belly_pain": ["belly pain", "belly ache"],
    "abnormal_menstruation": ["irregular periods", "periods problem", "heavy periods", "missed period",
                              "अनियमित माहवारी", "ਮਾਹਵਾਰੀ"],
    "watering_from_eyes": ["watery eyes", "watering eyes", "आंखों से पानी", "ਅੱਖਾਂ ਵਿੱਚੋਂ ਪਾਣੀ"],
    "increased_appetite": ["increased appetite", "eating more"],
    "polyuria": ["passing a lot of urine", "urinating a lot", "excess urination", "बहुत पेशाब", "ਬਹੁਤ ਪਿਸ਼ਾਬ"],
    "mucoid_sputum": ["mucoid sputum", "white phlegm"],
    "rusty_sputum": ["rusty sputum", "brown phlegm"],
    "lack_of_concentration": ["can't concentrate", "cannot concentrate", "poor concentration", "ध्यान नहीं लग"],
    "visual_disturbances": ["vision problem", "seeing spots", "visual disturbance", "flashing lights"],
    "coma": ["coma"],
    "stomach_bleeding": ["vomiting blood", "blood in vomit", "black stool", "खून की उल्टी"],
    "distention_of_abdomen": ["bloated abdomen", "distended abdomen"],
    "history_of_alcohol_consumption": ["drink alcohol", "drinking alcohol", "alcoholic", "i drink daily", "शराब",
                                       "ਸ਼ਰਾਬ"],
    "blood_in_sputum": ["blood in sputum", "coughing blood", "coughing up blood", "खांसी में खून", "ਖੰਘ ਵਿੱਚ ਖੂਨ"],
    "prominent_veins_on_calf": ["veins on legs", "bulging veins", "swollen veins", "नसें फूल"],
    "palpitations": ["palpitation", "palpitations", "heart pounding", "धड़कन", "ਧੜਕਣ"],
    "painful_walking": ["pain while walking", "painful walking", "चलने में दर्द", "ਤੁਰਨ ਵਿੱਚ ਦਰਦ"],
    "pus_filled_pimples": ["pimples", "pimple", "pus pimples", "मुंहासे", "ਮੁਹਾਸੇ"],
    "blackheads": ["blackheads", "blackhead"],
    "skin_peeling": ["peeling skin", "skin peeling", "त्वचा छिल", "ਚਮੜੀ ਉਤਰ"],
    "silver_like_dusting": ["silvery scales", "silver scales", "scaly skin", "scaly patches"],
    "blister": ["blister", "blisters", "फफोले", "छाले पड़", "ਛਾਲੇ"],
    "red_sore_around_nose": ["sore around nose", "red sore near nose"],
    "yellow_crust_ooze": ["yellow crust", "honey coloured crust", "oozing sores"],
}

# Words that must not produce a generic match on their own when a more specific one exists.
SPECIFIC_OVER_GENERIC = {"mild_fever": "high_fever", "chest_pain": "abdominal_pain"}

NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10, "few": 3, "couple of": 2, "ek": 1, "do": 2, "teen": 3, "char": 4,
             "paanch": 5, "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "ਇੱਕ": 1, "ਦੋ": 2, "ਤਿੰਨ": 3,
             "ਚਾਰ": 4, "ਪੰਜ": 5}
UNIT_DAYS = {"hour": 1 / 24, "hours": 1 / 24, "hr": 1 / 24, "hrs": 1 / 24, "day": 1, "days": 1, "din": 1,
             "week": 7, "weeks": 7, "hafte": 7, "hafta": 7, "month": 30, "months": 30, "mahine": 30, "mahina": 30,
             "year": 365, "years": 365, "saal": 365, "घंटे": 1 / 24, "घंटा": 1 / 24, "दिन": 1, "दिनों": 1,
             "हफ्ते": 7, "हफ़्ते": 7, "हफ्ता": 7, "सप्ताह": 7, "महीने": 30, "महीना": 30, "साल": 365, "ਘੰਟੇ": 1 / 24,
             "ਦਿਨ": 1, "ਦਿਨਾਂ": 1, "ਹਫ਼ਤੇ": 7, "ਹਫਤੇ": 7, "ਹਫ਼ਤਾ": 7, "ਮਹੀਨੇ": 30, "ਮਹੀਨਾ": 30, "ਸਾਲ": 365}
ONSET_PHRASES = [  # (regex, days)
    (r"\b(just now|few minutes|an hour ago|this morning|since morning|today|tonight|subah se|aaj se|abhi se)\b"
     r"|आज|अभी|सुबह से|ਅੱਜ|ਹੁਣੇ|ਸਵੇਰ ਤੋਂ", 0.3),
    (r"\b(day before yesterday|parso se|parson se)\b|परसों से|ਪਰਸੋਂ ਤੋਂ", 2),
    (r"\b(yesterday|last night|since yesterday|kal se|kal raat)\b|कल से|कल रात|ਕੱਲ੍ਹ ਤੋਂ|ਕੱਲ ਤੋਂ|ਕੱਲ੍ਹ ਰਾਤ", 1),
    (r"\b(last week|a week|since last week)\b|पिछले हफ्ते|ਪਿਛਲੇ ਹਫ਼ਤੇ", 7),
    (r"\b(last month|a month)\b|पिछले महीने|ਪਿਛਲੇ ਮਹੀਨੇ", 30),
    (r"\b(long time|for years|many months|chronic)\b|काफी समय|बहुत समय|ਕਾਫ਼ੀ ਸਮੇਂ", 90),
]
SEVERITY_WORDS = [  # (regex, score) - checked in order, first hit wins
    (r"\b(unbearable|worst|excruciating|extreme|very severe|terrible|can't bear|cannot bear)\b|असहनीय|बहुत ज़्यादा|"
     r"बहुत ज्यादा|बहुत तेज़|बहुत तेज|ਬਹੁਤ ਜ਼ਿਆਦਾ|ਬਹੁਤ ਤੇਜ਼|ਅਸਹਿ", 9),
    (r"\b(severe|very bad|very painful|intense|bahut)\b|तेज़ दर्द|तेज दर्द|ਤੇਜ਼ ਦਰਦ|ਬਹੁਤ", 8),
    (r"\b(moderate|quite bad|bad)\b|ठीक ठाक|मध्यम|ਦਰਮਿਆਨ", 5),
    (r"\b(mild|slight|little|a bit|minor|thoda|halka)\b|हल्का|थोड़ा|ਹਲਕਾ|ਥੋੜ੍ਹਾ", 3),
]

_SYMPTOM_PATTERNS: dict[str, list] | None = None


def _patterns(vocab: list[str]) -> dict[str, list]:
    global _SYMPTOM_PATTERNS
    if _SYMPTOM_PATTERNS is None:
        out = {}
        for sid in vocab:
            terms = {sid.replace("_", " ").replace("(", "").replace(")", "")} | set(SYNONYMS.get(sid, []))
            out[sid] = [term_regex(t) for t in sorted(terms, key=len, reverse=True)]
        _SYMPTOM_PATTERNS = out
    return _SYMPTOM_PATTERNS


@dataclass
class Extraction:
    symptoms: list[str] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)
    onset_days: float | None = None
    onset_text: str | None = None
    severity: int | None = None


def extract_symptoms(text: str, vocab: list[str]) -> tuple[list[str], dict[str, str]]:
    norm = normalize(text)
    found: dict[str, tuple[int, str]] = {}
    for sid, pats in _patterns(vocab).items():
        for p in pats:
            m = find_unnegated(p, norm)
            if m:
                found[sid] = (m.start(), m.group(0))
                break
    for specific, generic in SPECIFIC_OVER_GENERIC.items():
        if specific in found and generic in found and found[specific][1].endswith(found[generic][1]):
            found.pop(generic)
    # A plain "fever" maps to high_fever; "mild fever" must not also add high_fever.
    if "mild_fever" in found and "high_fever" in found and "high" not in found["high_fever"][1] \
            and found["high_fever"][1] in found["mild_fever"][1]:
        found.pop("high_fever")
    ordered = sorted(found, key=lambda s: found[s][0])
    return ordered, {s: found[s][1] for s in ordered}


def extract_onset(text: str) -> tuple[float | None, str | None]:
    norm = normalize(text)
    num = r"(\d+(?:\.\d+)?|" + "|".join(sorted(map(re.escape, NUM_WORDS), key=len, reverse=True)) + r")"
    unit = "(" + "|".join(sorted(map(re.escape, UNIT_DAYS), key=len, reverse=True)) + ")"
    m = re.search(num + r"\s*" + unit, norm)
    if m:
        raw = m.group(1)
        value = float(raw) if raw[0].isdigit() else NUM_WORDS.get(raw, 1)
        return round(value * UNIT_DAYS[m.group(2)], 2), m.group(0)
    for pattern, days in ONSET_PHRASES:
        m = re.search(pattern, norm)
        if m:
            return days, m.group(0)
    return None, None


def extract_severity(text: str) -> int | None:
    norm = normalize(text)
    m = re.search(r"(\d{1,2})\s*(?:/|out of|में से|ਵਿੱਚੋਂ)\s*10", norm) or \
        re.search(r"(?:severity|pain|level|scale)\s*(?:is|of|:|=)?\s*(\d{1,2})\b", norm)
    if m and 0 <= int(m.group(1)) <= 10:
        return max(1, int(m.group(1)))
    for pattern, score in SEVERITY_WORDS:
        if re.search(pattern, norm):
            return score
    return None


def extract(text: str, vocab: list[str]) -> Extraction:
    symptoms, evidence = extract_symptoms(text, vocab)
    onset_days, onset_text = extract_onset(text)
    return Extraction(symptoms=symptoms, evidence=evidence, onset_days=onset_days, onset_text=onset_text,
                      severity=extract_severity(text))
