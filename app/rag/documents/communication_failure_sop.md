---
doc_id: communication_failure_sop
title: Command and Telemetry Link Loss
version: 1.1
---

# Command and Telemetry Link Loss

## 1. Classification

- **Dropout** — under 30 seconds of silence. Often terrain or airframe
  attitude. Log it; take no action.
- **Link loss** — 30 seconds or more. The aircraft is now flying on its last
  instruction and no new command will reach it.

## 2. Response

On link loss, assume the aircraft is executing its onboard lost-link behaviour
(return to launch). The operator's job is to clear the airspace and the ground
area along that route, not to keep transmitting.

Do not dispatch a second aircraft along the same route to investigate until the
first aircraft's position is known or its lost-link return has had time to
complete. Two aircraft on the same track, one of them uncommandable, is worse
than one missing aircraft.

## 3. Mission handling

Mark the mission interrupted at its last confirmed checkpoint. Do not reassign
the mission to another aircraft while the original is unaccounted for — the
airspace conflict is unmanaged until it lands or is located.

## 4. Recurrence

Repeated link loss on one airframe in areas with normal coverage indicates a
radio or antenna fault. Flag for maintenance.
