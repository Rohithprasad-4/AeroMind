---
doc_id: mission_operations
title: Mission Operations, Checkpoints and Handover
version: 1.0
---

# Mission Operations, Checkpoints and Handover

## 1. Checkpoints

Checkpoints are saved on a grid-cell boundary and carry a label, the progress
at that point, and the position. Labels follow `ZONE_<zone>_GRID_<cell>`, for
example `ZONE_B_GRID_14`.

Save a checkpoint before any planned interruption and on crossing any zone
boundary. A mission without a checkpoint cannot be handed over: the replacement
has nothing to resume from, and the work already done would be repeated.

## 2. Handover

An interrupted mission may be transferred to another aircraft when the
replacement:

- carries every capability the mission requires;
- can reach the checkpoint position with reserve intact;
- can complete the remaining work and then reach a recovery site, also with
  reserve intact;
- is not committed to work of equal or higher priority.

The replacement resumes **from the checkpoint**. Restarting a mission from the
beginning after a handover is an operational error, not a safe default.

## 3. Selecting a replacement

Capability first: an aircraft that cannot carry the required payload is not a
candidate at any battery level. Then feasibility of the whole remaining job,
then priority conflicts, then distance and battery headroom.

Highest available battery is not the selection rule. An aircraft already close
to the checkpoint with adequate charge will normally complete the work sooner
than a fuller aircraft at the dock.

## 4. Priority

`CRITICAL` and `HIGH` missions may preempt an aircraft assigned to a `NORMAL`
or `LOW` mission. The preempted mission is checkpointed and returned to the
pending queue. A mission may not be preempted twice in one day without operator
review.

## 5. Completion

A mission is complete when coverage reaches 100% and the imagery has been
offloaded. Progress alone is not completion.
