# PressureNote

PressureNote examines original optical photographs of contact-sensitive film. It reads the visible red stain separately from the local film tint and keeps the detector's original measurement support.

- Inspect measured red regions, their native row profiles and nearby unstained stock. Compare the two-dimensional printed area or contact-film rim.
- Save an actual stain and select that finding in **Patch repeat check** on a same-grid repeat. The tool reuses the saved original footprint.
- In **Pale islands within a contact print**, limit the list to the pale islands in the drawn frame and adopt one only when its bright pale originals reach the luminance floor and the bright-pale ratio floor. Switch between “more bright pale originals” and “higher bright pale ratio”, then save the adopted island and its bright native positions.
- Select that saved island in **Paired image luminance** on the original and repeat captures. The same frame is reused with zero translation; a formerly bright pale point is confirmed darker only when it is measured in both captures and the repeat-minus-original difference reaches the negative luminance change limit. The whole-frame positive, negative and coverage statistics remain available.
- Compare native red marks between two already aligned scans and retain the original evidence with each finding.

PF-8 is a procedural demonstration. Red scores are optical measurements of original RGB. This project does not convert them into force, contact pressure or production acceptance.

[Fujifilm pressure-sensitive film features](https://www.fujifilm.com/us/en/business/industrial-materials/measurement-film/prescale/feature)
