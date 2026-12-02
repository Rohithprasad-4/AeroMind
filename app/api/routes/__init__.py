"""PHASE 14 — the routers, one per resource.

Split by the thing being addressed rather than by verb, so a reader looking
for "what can I do with a mission?" finds it in one file. Every handler in
here is three lines or fewer: resolve, delegate, project. Anything longer
would be business logic in a route, which section 27 forbids and which would
make the API a second place where the system's behaviour is decided.
"""

from app.api.routes import drones, evaluation, health, incidents, missions

__all__ = ["drones", "evaluation", "health", "incidents", "missions"]
