"""PHASE 15 — one module per page of the dashboard.

Each view takes a client and renders. They hold layout and nothing else: the
shaping is in :mod:`dashboard.transform`, the figures are in
:mod:`dashboard.charts`, and the decisions are in AeroMind, several layers
below the HTTP call. A view that computed something would be a second place
the system's behaviour is decided, which is the thing this phase must not do.
"""

from dashboard.views import evaluation, fleet, incidents, missions

__all__ = ["evaluation", "fleet", "incidents", "missions"]
