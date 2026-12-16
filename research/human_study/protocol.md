# Classroom pilot protocol

Status: written, not run. No participant was recruited. No row in the results file is a real person.

## Question

When the same detector and the same eligibility rule are used, does the specific sentence produce more correct first retakes than "Please try taking the photo again"?

## Eligibility

`research/human_study/mode.py` marks a trial eligible only when the specific policy names darkness, brightness, or blur. If the specific policy would say the photograph is clear or unsure, the generic condition does not ask for a retake. The live page defaults to the specific sentence. Its course control can switch to the generic sentence without changing the detector.

## Design that was not executed

Eight to twelve consenting classmates. Six boxes with fictional four-character labels. Print size, distance, and lighting matched across conditions. Each person does three tasks in each condition. The condition order alternates, and labels rotate so each label appears under both wordings. One retake. An independent person who does not know the condition transcribes the retake.

Primary outcome: correct first-retake transcriptions divided by eligible attempts.

Secondary fields in `results_template.csv`: retake time, missing retake, and a free note. Perceived usefulness is not collected until a consent form exists.

## What this sample cannot support

Classmates who can see the box are not a study of blind photographers. A claim about that group needs those photographers, accessible consent, and any approval the university requires. A room with no extra light is recorded as a property of the room, not as a detector error.

## Consent points to read aloud before any session

The photographs stay on the local machine unless the participant agrees to save them. Participation can stop at any time. The labels are fictional. The study compares two sentences. It does not grade the person.
