"""Schemas for the agent's decisions.

Asking a model to reply "1,3,4" and parsing that with a regex works until it
replies "Passages 1, 3 and 4 look useful" or "none of these". A schema makes the
provider enforce the shape instead, through its tool-calling machinery, so the
decision arrives as typed data rather than as text to be guessed at.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Where a question should go."""

    route: Literal["retrieve", "direct", "decline"] = Field(
        description=(
            "retrieve: search the documents. direct: no source needed, such as a "
            "greeting or a translation. decline: needs information the documents "
            "cannot contain, such as live data."
        )
    )


class RelevanceGrades(BaseModel):
    """Which of the numbered passages help answer the question."""

    relevant: List[int] = Field(
        default_factory=list,
        description="The numbers of the useful passages, counting from 1. Empty if none help.",
    )


class RewrittenQuery(BaseModel):
    query: str = Field(description="The question rewritten as a search query, meaning unchanged.")


class GroundednessCheck(BaseModel):
    supported: bool = Field(description="True if every factual claim in the answer follows from the context.")
