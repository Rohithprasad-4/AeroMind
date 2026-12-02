---
doc_id: drone_capabilities
title: Fleet Capabilities and Assignment Constraints
version: 1.0
---

# Fleet Capabilities and Assignment Constraints

## 1. Payloads

- `RGB_CAMERA` — general inspection and patrol. Fitted to every airframe.
- `THERMAL_CAMERA` — required for thermal survey, electrical inspection and
  any night search for people or heat sources.
- `ZOOM_CAMERA` — required for standoff inspection where approach is
  restricted.
- `LIDAR` — required for structural and volumetric survey, and for obstacle-
  rich environments.
- `SPOTLIGHT` / `SPEAKER` — response payloads, used when an aircraft is
  dispatched to an active situation rather than a survey.
- `NIGHT_FLIGHT` — lighting and certification for operations after civil
  twilight. An airframe without it may not be assigned a night mission whatever
  else it carries.

## 2. Assignment constraints

An aircraft may be assigned only if it is available, carries every required
capability, and can complete the mission and reach a recovery site with reserve
intact.

An aircraft flagged `MAINTENANCE_REQUIRED` is excluded from all new assignments
until the flag is cleared, regardless of battery state or proximity. This
exclusion is not advisory.

## 3. Response dispatch

Dispatching aircraft to an unusual-activity report requires a confirmed
assessment, not a raw sensor cue. Where the response calls for two aircraft,
they should carry complementary payloads — typically one thermal and one with a
spotlight — rather than duplicating the same sensor.

## 4. Sites

Rooftop and confined pads cost more charge on approach than the open dock and
require an accurate position fix. Prefer an open site when position quality is
degraded. A site that is offline, occupied or not safety-approved is not a
candidate under any circumstances.
