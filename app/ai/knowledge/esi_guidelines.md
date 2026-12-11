# Emergency Severity Index (ESI) – project summary

The Emergency Severity Index is a five-level emergency department triage algorithm. Level 1 is the most urgent and level 5 the least urgent. This file is a short paraphrased summary prepared for the project's retrieval step. The full ESI Implementation Handbook (published by the Emergency Nurses Association) is the authoritative source.

## Decision point A – Does the patient need an immediate life-saving intervention? (ESI 1)
Assign ESI level 1 when the patient is unresponsive, not breathing, has no pulse, is in severe respiratory distress, or has signs of shock or major active bleeding. Examples: cardiac arrest, unconsciousness, severe breathing difficulty with blue lips, seizure that does not stop, major trauma, anaphylaxis with airway swelling.

## Decision point B – Is this a high-risk situation, or is the patient confused, lethargic or disoriented, or in severe pain or distress? (ESI 2)
Assign ESI level 2 for high-risk presentations that should not wait. Examples: chest pain suspicious of heart attack, stroke signs (face droop, arm weakness, slurred speech), sudden severe headache, suicidal thoughts, vomiting blood or black stools, high fever with confusion or stiff neck, severe abdominal pain, very low blood sugar with confusion, pain rated 7 or more out of 10 with a worrying cause.

## Decision point C – How many different resources will the patient probably need?
Resources are things such as blood tests, imaging (X-ray, ultrasound, CT), IV fluids or medicines, specialist consultation or a simple procedure. A prescription or a physical examination is not counted as a resource.
- Two or more resources: ESI level 3. Examples: fever with jaundice needing blood tests and ultrasound; abdominal pain needing tests; suspected pneumonia needing an X-ray and blood tests; dengue-like fever needing platelet monitoring.
- One resource: ESI level 4. Examples: urine infection needing a urine test; a simple skin infection; a sprain needing one X-ray.
- No resources: ESI level 5. Examples: common cold, mild rash, acne, prescription refill.

## Decision point D – Danger-zone vital signs
If a patient who would be level 3 has danger-zone vital signs (for adults roughly heart rate over 100, breathing rate over 20, or oxygen saturation under 92 percent), consider moving them up to ESI level 2.

## Using ESI in this application
- ESI 1 and 2 are treated as high risk and open the emergency workflow (nearby hospitals, SOS, ambulance).
- ESI 3 means the patient should see a doctor within 24 hours.
- ESI 4 and 5 mean booking a routine appointment with the recommended department.
- The application must never under-triage: when information is missing or a step fails, it chooses the more urgent level.
- The result is decision support, not a diagnosis.
