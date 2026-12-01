# Contribution: Rithvik Hemanth

Capstone Project Phase 3, Team 107. Guide: Prof. Udayabhaskara N.

## My areas

- **Testing and results.** The component results: sentence roles (macro-F1 0.807), BNS and Hindi retrieval (53/60 and 52/60), case analysis (65% name a correct offence), the output guard (112/120 held-out verdicts caught), prompt injection (0/24 attacks succeeded with the defences) and judgment-citation faithfulness.
- **Explanations and the bias check.** What each explanation measures and how faithful it is (26 of 38 key facts confirmed; 86% of the sections it relies on are decisive). The bias check, and why its results are reported as signals rather than proof.
- **Data set creation.** Rhetorical-role labelling with the team (4,275 labels from the team sheet), and data review: case-name metadata and duplicate cleanup.
- **Presentation:** slides 20–29 of the ESA deck (component results, explanations and bias, schedule, documentation, lessons learnt, conclusion, references).

## What I'd point a reader to

- `README.md` → *Results*: every headline and component number
- `docs/reports/explainability.md`: the bias evaluation, stage by stage
- `backend/scripts/reproduce.py`: rebuilds every table from the saved results

<!-- Edit the lists above so they match exactly what you did before committing. -->
