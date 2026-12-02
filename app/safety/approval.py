"""PHASE 6 — the authorisation token that connects safety to execution.

The architecture says tools may only run after the safety engine approves. A
comment saying so is not an architecture; this module makes it a property of
the code.

An :class:`Approval` is a **one-shot capability**. The safety engine mints one
when, and only when, it returns ``APPROVED``. It is bound to a specific action
and a fingerprint of that action's exact arguments, and it is consumed the
first time a tool uses it. A mutating tool that is handed no approval, an
approval for a different action, an approval whose arguments do not match, or
an approval that has already been spent, raises and changes nothing.

That makes four bypass routes impossible rather than discouraged:

* calling a mutating tool directly with no approval;
* approving ``RETURN_TO_MAIN_DOCK`` and executing ``REASSIGN_MISSION``;
* approving a return to ``SL-01`` and executing a return to ``SL-02``;
* replaying one approval to run the same action twice.

The registry is deliberately in-process and in-memory. AeroMind runs one
workflow at a time in one process; a distributed token service would be
security theatre at this scale, and section 16 of the Phase 6 brief rules out
inventing an external approval service.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from app.graph.state import ActionType

logger = logging.getLogger(__name__)


class ApprovalError(RuntimeError):
    """A tool was asked to act without valid, unspent authorisation."""


def fingerprint(arguments: dict[str, Any]) -> str:
    """A stable hash of an action's arguments.

    Sorted keys and ``default=str`` so that the same arguments always produce
    the same fingerprint regardless of dict ordering or value types. Only the
    first 16 hex characters are kept: this is a tamper check between two
    functions in one process, not a cryptographic commitment.
    """
    payload = json.dumps(arguments or {}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Approval:
    """Authorisation to perform one action, once.

    Frozen, so a caller cannot widen it after it has been issued.
    """

    token: str
    action: ActionType
    arguments_fingerprint: str
    granted_by: str
    issued_at: datetime

    def describe(self) -> str:
        return f"{self.action.value} approved by {self.granted_by} ({self.token[:8]})"


class ApprovalRegistry:
    """Issues approvals and spends them exactly once."""

    def __init__(self) -> None:
        self._outstanding: dict[str, Approval] = {}

    def issue(
        self,
        action: ActionType,
        arguments: dict[str, Any],
        *,
        granted_by: str = "safety-engine",
    ) -> Approval:
        approval = Approval(
            token=secrets.token_hex(16),
            action=action,
            arguments_fingerprint=fingerprint(arguments),
            granted_by=granted_by,
            issued_at=datetime.now(timezone.utc),
        )
        self._outstanding[approval.token] = approval
        logger.info("safety: issued approval for %s by %s", action.value, granted_by)
        return approval

    def consume(
        self,
        approval: Optional[Approval],
        *,
        action: ActionType,
        arguments: dict[str, Any],
    ) -> Approval:
        """Spend an approval, or raise :class:`ApprovalError`.

        Every failure mode is distinguished in the message, because "not
        authorised" on its own is useless when something goes wrong at 3am.
        """
        if approval is None:
            raise ApprovalError(
                f"{action.value} is a mutating action and was called with no safety "
                "approval. Tools execute only what the safety engine has authorised."
            )
        if approval.token not in self._outstanding:
            raise ApprovalError(
                f"approval {approval.token[:8]} is unknown or has already been used. "
                "Approvals are single-use."
            )
        if approval.action is not action:
            raise ApprovalError(
                f"approval {approval.token[:8]} authorises {approval.action.value}, "
                f"not {action.value}."
            )
        expected = fingerprint(arguments)
        if approval.arguments_fingerprint != expected:
            raise ApprovalError(
                f"approval {approval.token[:8]} was issued for different arguments "
                f"({approval.arguments_fingerprint} != {expected}). The action changed "
                "after it was approved."
            )

        self._outstanding.pop(approval.token)
        logger.info("safety: consumed %s", approval.describe())
        return approval

    def outstanding(self) -> int:
        """How many approvals have been issued and not yet used."""
        return len(self._outstanding)

    def revoke_all(self) -> None:
        """Drop every outstanding approval. Used between test cases."""
        self._outstanding.clear()


# The process-wide registry. Both the safety engine and the tool layer use it,
# which is what ties issuing and spending together.
APPROVALS = ApprovalRegistry()
