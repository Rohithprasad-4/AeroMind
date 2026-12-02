---
doc_id: gps_failure_sop
title: GNSS Degradation and Position Loss
version: 1.0
---

# GNSS Degradation and Position Loss

## 1. Classification

- **Degraded** — fix quality between 0.2 and 0.6, or HDOP above 4. Position is
  usable but imprecise.
- **Lost** — fix quality below 0.2, fewer than 5 satellites, or no fix.

## 2. Response to degradation

Inspection and survey work requiring accurate positioning must be suspended:
imagery captured on a degraded fix cannot be georeferenced reliably and will
have to be reflown. Save a checkpoint and hold position.

Return to the dock may continue on a degraded fix if the route is clear of
obstacles and the remaining distance is short. Precision approaches to confined
or rooftop pads must not be attempted on a degraded fix — prefer an open site
even if it is further away.

## 3. Response to loss

Treat as a loss-of-control-authority event. The aircraft holds, climbs to the
surveyed obstacle-clearance altitude if safe, and attempts reacquisition.
Escalate to a human controller; do not attempt an automated landing without
position.

## 4. Recurrence

Repeated GNSS incidents on the same airframe, in areas where other aircraft
hold a clean fix, point to a receiver or antenna fault rather than the
environment. Flag the airframe for maintenance inspection.
