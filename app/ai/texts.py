"""Assistant messages in English, Hindi and Punjabi (used when no LLM is configured, and for fixed prompts)."""
from __future__ import annotations

T = {
    "en": {
        "greet_ask": "Please describe what you are feeling: your main symptoms, since when, and how bad it is. "
                     "You can also upload a lab report or prescription (TXT, PDF or JPEG).",
        "no_symptoms": "I couldn't recognise any symptoms in that. Please describe them in simple words, for example "
                       "\"fever and headache since 2 days\".",
        "ask_onset_severity": "Thanks. I noted: {symptoms}. Two quick questions: since when do you have this, and "
                              "how bad is it on a scale of 1 to 10?",
        "ask_onset": "Since when do you have these symptoms?",
        "ask_severity": "How bad is it on a scale of 1 (mild) to 10 (worst)?",
        "ask_more": "Do you also have any of these? Tap all that apply, or choose \"None of these\".",
        "none_of_these": "None of these",
        "onset_options": [("0.3", "Today"), ("2", "1–3 days"), ("5", "4–7 days"), ("14", "1–4 weeks"),
                          ("60", "More than a month")],
        "severity_options": [("3", "Mild (1–3)"), ("6", "Moderate (4–6)"), ("8", "Severe (7–8)"),
                             ("10", "Worst ever (9–10)")],
        "result": "Here is my assessment. Department to visit: {dept}. Urgency: {urgency}.",
        "result_low_conf": "I'm not confident about the cause from these symptoms. Please see a General Medicine "
                           "doctor in person. Urgency: {urgency}.",
        "fallback": "I couldn't complete the assessment safely. Please see a doctor in person, and if you feel very "
                    "unwell go to the nearest hospital.",
        "emergency": "⚠️ This could be an emergency ({reason}). Call 108 for an ambulance or 112 now, or go to the "
                     "nearest emergency department. Do not wait for an appointment.",
        "self_harm": "You don't have to go through this alone. Please call Tele-MANAS on 14416 (free, 24×7) or 112 "
                     "now, and tell someone near you how you are feeling.",
        "info_intro": "Here is general information about {disease}. It is not a prescription; a doctor decides the "
                      "treatment.",
        "info_unknown": "I don't have information on that yet. You can describe your symptoms and I'll suggest a "
                        "department.",
        "report_read": "I read your {kind} ({n} tests found). {flagged}",
        "report_flagged": "Results to discuss with a doctor: {items}.",
        "report_ok": "All recognised values are within typical ranges.",
        "report_none": "I could read the text but didn't find any lab values I recognise.",
        "report_empty": "I couldn't read any text from this file.",
        "report_next": "Do you have any symptoms right now? Describe them and I'll suggest a department.",
        "report_complaints": "From the note I noted these complaints: {items}.",
        "after_result": "You can ask about the condition (causes, treatment, medicines), or describe new symptoms to "
                        "start a new check.",
        "after_emergency": "This still needs emergency care. Please do not wait: call 108 (ambulance) or 112 now, "
                           "or go to the nearest emergency department. Open the Emergency screen for nearby "
                           "hospitals and first aid.",
        "urgency": {1: "Emergency – immediate care", 2: "Very urgent – within hours",
                    3: "Urgent – within 24 hours", 4: "Standard – book an appointment", 5: "Routine care"},
    },
    "hi": {
        "greet_ask": "कृपया बताइए आप क्या महसूस कर रहे हैं: मुख्य लक्षण, कब से, और कितना ज़्यादा। आप लैब रिपोर्ट या पर्चा "
                     "(TXT, PDF या JPEG) भी अपलोड कर सकते हैं।",
        "no_symptoms": "मैं इसमें कोई लक्षण नहीं पहचान पाया। कृपया आसान शब्दों में बताइए, जैसे \"2 दिन से बुखार और सिरदर्द\"।",
        "ask_onset_severity": "धन्यवाद। मैंने नोट किया: {symptoms}। दो छोटे सवाल: यह कब से है, और 1 से 10 में कितना "
                              "ज़्यादा है?",
        "ask_onset": "ये लक्षण कब से हैं?",
        "ask_severity": "1 (हल्का) से 10 (सबसे ज़्यादा) में यह कितना है?",
        "ask_more": "क्या आपको इनमें से कुछ और भी है? जो भी हो उन पर टैप करें, या \"इनमें से कोई नहीं\" चुनें।",
        "none_of_these": "इनमें से कोई नहीं",
        "onset_options": [("0.3", "आज"), ("2", "1–3 दिन"), ("5", "4–7 दिन"), ("14", "1–4 हफ़्ते"),
                          ("60", "एक महीने से ज़्यादा")],
        "severity_options": [("3", "हल्का (1–3)"), ("6", "मध्यम (4–6)"), ("8", "तेज़ (7–8)"),
                             ("10", "बहुत ज़्यादा (9–10)")],
        "result": "मेरा आकलन: दिखाने के लिए विभाग: {dept}। तात्कालिकता: {urgency}।",
        "result_low_conf": "इन लक्षणों से कारण के बारे में मैं निश्चित नहीं हूँ। कृपया जनरल मेडिसिन डॉक्टर को व्यक्तिगत रूप से "
                           "दिखाएँ। तात्कालिकता: {urgency}।",
        "fallback": "मैं आकलन सुरक्षित रूप से पूरा नहीं कर सका। कृपया डॉक्टर को व्यक्तिगत रूप से दिखाएँ, और बहुत तबीयत खराब "
                    "हो तो नज़दीकी अस्पताल जाएँ।",
        "emergency": "⚠️ यह आपात स्थिति हो सकती है ({reason})। एम्बुलेंस के लिए 108 या 112 पर अभी कॉल करें, या नज़दीकी "
                     "आपातकालीन विभाग जाएँ। अपॉइंटमेंट का इंतज़ार न करें।",
        "self_harm": "आप अकेले नहीं हैं। कृपया अभी टेली-मानस 14416 (मुफ़्त, 24×7) या 112 पर कॉल करें, और अपने पास किसी "
                     "को बताइए कि आप कैसा महसूस कर रहे हैं।",
        "info_intro": "{disease} के बारे में सामान्य जानकारी। यह पर्चा नहीं है; इलाज डॉक्टर तय करते हैं।",
        "info_unknown": "इसकी जानकारी अभी मेरे पास नहीं है। आप अपने लक्षण बताइए, मैं विभाग सुझाऊँगा।",
        "report_read": "मैंने आपकी {kind} पढ़ी ({n} जाँचें मिलीं)। {flagged}",
        "report_flagged": "डॉक्टर से बात करने लायक नतीजे: {items}।",
        "report_ok": "पहचाने गए सभी मान सामान्य सीमा में हैं।",
        "report_none": "मैं टेक्स्ट पढ़ पाया, पर कोई पहचानी जाने वाली लैब वैल्यू नहीं मिली।",
        "report_empty": "मैं इस फ़ाइल से कोई टेक्स्ट नहीं पढ़ पाया।",
        "report_next": "क्या अभी आपको कोई लक्षण है? बताइए, मैं विभाग सुझाऊँगा।",
        "report_complaints": "नोट में मुझे ये शिकायतें मिलीं: {items}।",
        "after_result": "आप बीमारी के बारे में पूछ सकते हैं (कारण, इलाज, दवाएँ), या नई जाँच के लिए नए लक्षण बताइए।",
        "after_emergency": "इसमें अब भी तुरंत इलाज की ज़रूरत है। इंतज़ार न करें: अभी 108 (एम्बुलेंस) या 112 पर कॉल करें, "
                           "या नज़दीकी इमरजेंसी विभाग जाएँ। पास के अस्पताल और प्राथमिक उपचार के लिए Emergency स्क्रीन खोलें।",
        "urgency": {1: "आपात – तुरंत इलाज", 2: "बहुत ज़रूरी – कुछ घंटों में", 3: "ज़रूरी – 24 घंटे में",
                    4: "सामान्य – अपॉइंटमेंट लें", 5: "नियमित देखभाल"},
    },
    "pa": {
        "greet_ask": "ਕਿਰਪਾ ਕਰਕੇ ਦੱਸੋ ਤੁਸੀਂ ਕੀ ਮਹਿਸੂਸ ਕਰ ਰਹੇ ਹੋ: ਮੁੱਖ ਲੱਛਣ, ਕਦੋਂ ਤੋਂ, ਅਤੇ ਕਿੰਨਾ ਜ਼ਿਆਦਾ। ਤੁਸੀਂ ਲੈਬ ਰਿਪੋਰਟ ਜਾਂ "
                     "ਪਰਚੀ (TXT, PDF ਜਾਂ JPEG) ਵੀ ਅੱਪਲੋਡ ਕਰ ਸਕਦੇ ਹੋ।",
        "no_symptoms": "ਮੈਂ ਇਸ ਵਿੱਚ ਕੋਈ ਲੱਛਣ ਨਹੀਂ ਪਛਾਣ ਸਕਿਆ। ਕਿਰਪਾ ਕਰਕੇ ਸੌਖੇ ਸ਼ਬਦਾਂ ਵਿੱਚ ਦੱਸੋ, ਜਿਵੇਂ \"2 ਦਿਨਾਂ ਤੋਂ ਬੁਖਾਰ ਅਤੇ ਸਿਰਦਰਦ\"।",
        "ask_onset_severity": "ਧੰਨਵਾਦ। ਮੈਂ ਨੋਟ ਕੀਤਾ: {symptoms}। ਦੋ ਛੋਟੇ ਸਵਾਲ: ਇਹ ਕਦੋਂ ਤੋਂ ਹੈ, ਅਤੇ 1 ਤੋਂ 10 ਵਿੱਚ ਕਿੰਨਾ "
                              "ਜ਼ਿਆਦਾ ਹੈ?",
        "ask_onset": "ਇਹ ਲੱਛਣ ਕਦੋਂ ਤੋਂ ਹਨ?",
        "ask_severity": "1 (ਹਲਕਾ) ਤੋਂ 10 (ਸਭ ਤੋਂ ਜ਼ਿਆਦਾ) ਵਿੱਚ ਇਹ ਕਿੰਨਾ ਹੈ?",
        "ask_more": "ਕੀ ਤੁਹਾਨੂੰ ਇਹਨਾਂ ਵਿੱਚੋਂ ਕੁਝ ਹੋਰ ਵੀ ਹੈ? ਜੋ ਵੀ ਹੋਵੇ ਉਸ 'ਤੇ ਟੈਪ ਕਰੋ, ਜਾਂ \"ਇਹਨਾਂ ਵਿੱਚੋਂ ਕੋਈ ਨਹੀਂ\" ਚੁਣੋ।",
        "none_of_these": "ਇਹਨਾਂ ਵਿੱਚੋਂ ਕੋਈ ਨਹੀਂ",
        "onset_options": [("0.3", "ਅੱਜ"), ("2", "1–3 ਦਿਨ"), ("5", "4–7 ਦਿਨ"), ("14", "1–4 ਹਫ਼ਤੇ"),
                          ("60", "ਇੱਕ ਮਹੀਨੇ ਤੋਂ ਵੱਧ")],
        "severity_options": [("3", "ਹਲਕਾ (1–3)"), ("6", "ਦਰਮਿਆਨਾ (4–6)"), ("8", "ਤੇਜ਼ (7–8)"),
                             ("10", "ਬਹੁਤ ਜ਼ਿਆਦਾ (9–10)")],
        "result": "ਮੇਰਾ ਮੁਲਾਂਕਣ: ਦਿਖਾਉਣ ਲਈ ਵਿਭਾਗ: {dept}। ਜ਼ਰੂਰੀਅਤ: {urgency}।",
        "result_low_conf": "ਇਹਨਾਂ ਲੱਛਣਾਂ ਤੋਂ ਕਾਰਨ ਬਾਰੇ ਮੈਨੂੰ ਪੱਕਾ ਨਹੀਂ ਪਤਾ। ਕਿਰਪਾ ਕਰਕੇ ਜਨਰਲ ਮੈਡੀਸਨ ਡਾਕਟਰ ਨੂੰ ਖੁਦ ਮਿਲੋ। "
                           "ਜ਼ਰੂਰੀਅਤ: {urgency}।",
        "fallback": "ਮੈਂ ਮੁਲਾਂਕਣ ਸੁਰੱਖਿਅਤ ਢੰਗ ਨਾਲ ਪੂਰਾ ਨਹੀਂ ਕਰ ਸਕਿਆ। ਕਿਰਪਾ ਕਰਕੇ ਡਾਕਟਰ ਨੂੰ ਖੁਦ ਮਿਲੋ, ਅਤੇ ਬਹੁਤ ਤਬੀਅਤ ਖਰਾਬ ਹੋਵੇ "
                    "ਤਾਂ ਨੇੜਲੇ ਹਸਪਤਾਲ ਜਾਓ।",
        "emergency": "⚠️ ਇਹ ਐਮਰਜੈਂਸੀ ਹੋ ਸਕਦੀ ਹੈ ({reason})। ਐਂਬੂਲੈਂਸ ਲਈ 108 ਜਾਂ 112 'ਤੇ ਹੁਣੇ ਕਾਲ ਕਰੋ, ਜਾਂ ਨੇੜਲੇ ਐਮਰਜੈਂਸੀ "
                     "ਵਿਭਾਗ ਜਾਓ। ਅਪਾਇੰਟਮੈਂਟ ਦੀ ਉਡੀਕ ਨਾ ਕਰੋ।",
        "self_harm": "ਤੁਸੀਂ ਇਕੱਲੇ ਨਹੀਂ ਹੋ। ਕਿਰਪਾ ਕਰਕੇ ਹੁਣੇ ਟੈਲੀ-ਮਾਨਸ 14416 (ਮੁਫ਼ਤ, 24×7) ਜਾਂ 112 'ਤੇ ਕਾਲ ਕਰੋ, ਅਤੇ ਆਪਣੇ ਨੇੜੇ "
                     "ਕਿਸੇ ਨੂੰ ਦੱਸੋ ਕਿ ਤੁਸੀਂ ਕਿਵੇਂ ਮਹਿਸੂਸ ਕਰ ਰਹੇ ਹੋ।",
        "info_intro": "{disease} ਬਾਰੇ ਆਮ ਜਾਣਕਾਰੀ। ਇਹ ਪਰਚੀ ਨਹੀਂ ਹੈ; ਇਲਾਜ ਡਾਕਟਰ ਤੈਅ ਕਰਦੇ ਹਨ।",
        "info_unknown": "ਇਸ ਦੀ ਜਾਣਕਾਰੀ ਹਾਲੇ ਮੇਰੇ ਕੋਲ ਨਹੀਂ ਹੈ। ਤੁਸੀਂ ਆਪਣੇ ਲੱਛਣ ਦੱਸੋ, ਮੈਂ ਵਿਭਾਗ ਸੁਝਾਵਾਂਗਾ।",
        "report_read": "ਮੈਂ ਤੁਹਾਡੀ {kind} ਪੜ੍ਹੀ ({n} ਜਾਂਚਾਂ ਮਿਲੀਆਂ)। {flagged}",
        "report_flagged": "ਡਾਕਟਰ ਨਾਲ ਗੱਲ ਕਰਨ ਵਾਲੇ ਨਤੀਜੇ: {items}।",
        "report_ok": "ਪਛਾਣੇ ਗਏ ਸਾਰੇ ਮੁੱਲ ਆਮ ਸੀਮਾ ਵਿੱਚ ਹਨ।",
        "report_none": "ਮੈਂ ਟੈਕਸਟ ਪੜ੍ਹ ਸਕਿਆ, ਪਰ ਕੋਈ ਪਛਾਣਨਯੋਗ ਲੈਬ ਮੁੱਲ ਨਹੀਂ ਮਿਲਿਆ।",
        "report_empty": "ਮੈਂ ਇਸ ਫ਼ਾਈਲ ਵਿੱਚੋਂ ਕੋਈ ਟੈਕਸਟ ਨਹੀਂ ਪੜ੍ਹ ਸਕਿਆ।",
        "report_next": "ਕੀ ਹੁਣ ਤੁਹਾਨੂੰ ਕੋਈ ਲੱਛਣ ਹੈ? ਦੱਸੋ, ਮੈਂ ਵਿਭਾਗ ਸੁਝਾਵਾਂਗਾ।",
        "report_complaints": "ਨੋਟ ਵਿੱਚ ਮੈਨੂੰ ਇਹ ਸ਼ਿਕਾਇਤਾਂ ਮਿਲੀਆਂ: {items}।",
        "after_result": "ਤੁਸੀਂ ਬਿਮਾਰੀ ਬਾਰੇ ਪੁੱਛ ਸਕਦੇ ਹੋ (ਕਾਰਨ, ਇਲਾਜ, ਦਵਾਈਆਂ), ਜਾਂ ਨਵੀਂ ਜਾਂਚ ਲਈ ਨਵੇਂ ਲੱਛਣ ਦੱਸੋ।",
        "after_emergency": "ਇਸ ਨੂੰ ਅਜੇ ਵੀ ਤੁਰੰਤ ਇਲਾਜ ਦੀ ਲੋੜ ਹੈ। ਉਡੀਕ ਨਾ ਕਰੋ: ਹੁਣੇ 108 (ਐਂਬੂਲੈਂਸ) ਜਾਂ 112 'ਤੇ ਕਾਲ ਕਰੋ, "
                           "ਜਾਂ ਨੇੜਲੇ ਐਮਰਜੈਂਸੀ ਵਿਭਾਗ ਜਾਓ। ਨੇੜਲੇ ਹਸਪਤਾਲਾਂ ਅਤੇ ਮੁੱਢਲੀ ਸਹਾਇਤਾ ਲਈ Emergency ਸਕ੍ਰੀਨ ਖੋਲ੍ਹੋ।",
        "urgency": {1: "ਐਮਰਜੈਂਸੀ – ਤੁਰੰਤ ਇਲਾਜ", 2: "ਬਹੁਤ ਜ਼ਰੂਰੀ – ਕੁਝ ਘੰਟਿਆਂ ਵਿੱਚ", 3: "ਜ਼ਰੂਰੀ – 24 ਘੰਟਿਆਂ ਵਿੱਚ",
                    4: "ਆਮ – ਅਪਾਇੰਟਮੈਂਟ ਲਓ", 5: "ਨਿਯਮਤ ਦੇਖਭਾਲ"},
    },
}

DEPT_NAMES = {
    "en": {"GENMED": "General Medicine", "CARDIO": "Cardiology", "NEURO": "Neurology", "DERM": "Dermatology",
           "GASTRO": "Gastroenterology & Hepatology", "PULMO": "Pulmonology", "ENDO": "Endocrinology",
           "ORTHO": "Orthopaedics", "INFECT": "Infectious Diseases", "ENT": "ENT", "URO": "Urology",
           "SURG": "General Surgery", "PAED": "Paediatrics", "GYN": "Obstetrics & Gynaecology"},
    "hi": {"GENMED": "जनरल मेडिसिन", "CARDIO": "हृदय रोग (कार्डियोलॉजी)", "NEURO": "न्यूरोलॉजी", "DERM": "त्वचा रोग",
           "GASTRO": "पेट व लिवर रोग", "PULMO": "फेफड़े व सांस रोग", "ENDO": "एंडोक्राइनोलॉजी", "ORTHO": "हड्डी रोग",
           "INFECT": "संक्रामक रोग", "ENT": "नाक-कान-गला", "URO": "मूत्र रोग", "SURG": "जनरल सर्जरी",
           "PAED": "बाल रोग", "GYN": "स्त्री व प्रसूति रोग"},
    "pa": {"GENMED": "ਜਨਰਲ ਮੈਡੀਸਨ", "CARDIO": "ਦਿਲ ਦੇ ਰੋਗ (ਕਾਰਡੀਓਲੋਜੀ)", "NEURO": "ਨਿਊਰੋਲੋਜੀ", "DERM": "ਚਮੜੀ ਰੋਗ",
           "GASTRO": "ਪੇਟ ਅਤੇ ਜਿਗਰ ਰੋਗ", "PULMO": "ਫੇਫੜੇ ਅਤੇ ਸਾਹ ਰੋਗ", "ENDO": "ਐਂਡੋਕ੍ਰਾਈਨੋਲੋਜੀ", "ORTHO": "ਹੱਡੀ ਰੋਗ",
           "INFECT": "ਲਾਗ ਦੇ ਰੋਗ", "ENT": "ਨੱਕ-ਕੰਨ-ਗਲਾ", "URO": "ਪਿਸ਼ਾਬ ਰੋਗ", "SURG": "ਜਨਰਲ ਸਰਜਰੀ",
           "PAED": "ਬੱਚਿਆਂ ਦੇ ਰੋਗ", "GYN": "ਔਰਤਾਂ ਅਤੇ ਜਣੇਪਾ ਰੋਗ"},
}


def t(lang: str, key: str, **kw):
    value = T.get(lang, T["en"]).get(key, T["en"][key])
    return value.format(**kw) if isinstance(value, str) and kw else value


def dept_name(lang: str, code: str) -> str:
    return DEPT_NAMES.get(lang, DEPT_NAMES["en"]).get(code, code)


def urgency(lang: str, level: int) -> str:
    return t(lang, "urgency")[level]
