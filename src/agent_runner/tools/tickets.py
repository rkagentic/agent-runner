"""``create_ticket``: the one write tool. It needs human approval before it runs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from agent_runner.models import Ticket
from agent_runner.tools.base import ToolContext, ToolResult


class CreateTicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200, description="Short summary of the ticket.")
    body: str = Field(min_length=1, max_length=5000, description="Details and context.")
    priority: Literal["low", "normal", "high"] = Field(default="normal")


def run_create_ticket(params: CreateTicketInput, ctx: ToolContext) -> ToolResult:
    """Insert the ticket in the caller's transaction.

    The same transaction records the tool result, so either both commit or neither does. The
    idempotency key makes a repeated execution for the same tool call return the original
    ticket instead of creating a second one.
    """
    session = ctx.session
    if session is None:  # pragma: no cover - guarded by ToolSpec.transactional
        raise RuntimeError("create_ticket must run inside the step transaction")

    key = f"{ctx.run_id}:{ctx.tool_use_id}"
    statement = (
        insert(Ticket)
        .values(
            idempotency_key=key,
            run_id=ctx.run_id,
            title=params.title,
            body=params.body,
            priority=params.priority,
        )
        .on_conflict_do_nothing(index_elements=[Ticket.idempotency_key])
        .returning(Ticket.id)
    )
    ticket_id = session.execute(statement).scalar_one_or_none()
    created = ticket_id is not None
    if ticket_id is None:
        ticket_id = session.execute(
            select(Ticket.id).where(Ticket.idempotency_key == key)
        ).scalar_one()
    return ToolResult.ok(
        {
            "ticket_id": ticket_id,
            "created": created,
            "title": params.title,
            "priority": params.priority,
        }
    )
