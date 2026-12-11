"""Held-out vignettes: written AFTER the rules were tuned on cases.py and run once, unchanged.
Use these numbers as the reported result; cases.py is the development set."""

CASES = [
    # ESI 1
    ("My grandfather is not responding and his breathing has stopped", 0.1, 10, 1),
    ("Gasping for breath after an asthma attack, can't speak", 0.1, 10, 1),
    ("My wife cut her hand badly, a lot of blood is coming out", 0.1, 9, 1),
    ("Her tongue is swelling after taking an injection", 0.1, 9, 1),
    ("ਉਹ ਸਾਹ ਨਹੀਂ ਲੈ ਰਿਹਾ", 0.1, 10, 1),
    ("बच्चे को दौरा पड़ा है और रुक नहीं रहा", 0.1, 10, 1),
    # ESI 2
    ("Pressure in my chest and pain in my jaw since 20 minutes", 0.05, 8, 2),
    ("Can't move my right arm and my speech is slurred", 0.1, 8, 2),
    ("Sudden severe headache like never before", 0.05, 10, 2),
    ("My son was in a road accident and hit his head", 0.1, 7, 2),
    ("Blood in vomit this morning", 0.3, 7, 2),
    ("My daughter swallowed rat poison", 0.1, 9, 2),
    ("I feel suicidal", 1, 9, 2),
    ("She collapsed in the kitchen and is now awake", 0.1, 6, 2),
    ("Pregnant and severe pain in the stomach", 0.1, 9, 2),
    ("सीने में दर्द और पसीना आ रहा है", 0.1, 8, 2),
    ("Fever with confusion in my old mother", 0.5, 8, 2),
    ("Bitten by a snake near the river", 0.1, 8, 2),
    # ESI 3
    ("High fever and vomiting since 3 days, very weak", 3, 7, 3),
    ("Fever, chills and severe body ache since 4 days", 4, 7, 3),
    ("Jaundice with fever and loss of appetite for a week", 7, 6, 3),
    ("Diarrhoea many times since morning, feeling dehydrated", 0.3, 7, 3),
    ("Burning urination, back pain and high fever", 2, 7, 3),
    ("Cough with high fever and breathlessness for 5 days", 5, 7, 3),
    ("Severe stomach pain with vomiting for 2 days", 2, 8, 3),
    ("Red spots on body with high fever and joint pain", 3, 7, 3),
    ("ਤੇਜ਼ ਬੁਖਾਰ ਅਤੇ ਉਲਟੀ 3 ਦਿਨਾਂ ਤੋਂ", 3, 7, 3),
    ("Blood in stool and weakness for 4 days", 4, 6, 3),
    # ESI 4
    ("Pain while urinating since yesterday, no fever", 1, 4, 4),
    ("Swollen painful knee after playing football", 1, 5, 4),
    ("Back pain for 2 weeks, moderate", 14, 5, 4),
    ("Throat pain and mild fever since yesterday", 1, 4, 4),
    ("Feeling tired and weak for 2 months", 60, 4, 4),
    ("Itchy red rash spreading on the arm for 10 days", 10, 4, 4),
    ("घुटनों में दर्द है चलने में", 60, 5, 4),
    ("Ear pain and blocked ear since 3 days", 3, 5, 4),
    # ESI 5
    ("Sneezing and runny nose, mild", 1, 2, 5),
    ("Small pimples on forehead", 30, 1, 5),
    ("Mild gas and indigestion after dinner", 0.3, 2, 5),
    ("Slight itching on scalp", 14, 1, 5),
    ("Mild cough since yesterday", 1, 2, 5),
    ("हल्की खांसी है", 1, 2, 5),
    ("Mild constipation", 2, 2, 5),
    ("Watery eyes in the morning, mild", 5, 1, 5),
]
