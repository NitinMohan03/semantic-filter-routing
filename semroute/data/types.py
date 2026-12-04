"""Core data types shared by loaders, scorers, routers and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Category = Literal["factual", "subjective", "unknown"]


@dataclass(frozen=True)
class Record:
    """One row to be filtered. `label` is the human ground truth if available."""

    id: str
    text: str
    label: bool | None = None


@dataclass(frozen=True)
class Query:
    """A semantic filter, e.g. 'the review mentions battery problems'."""

    id: str
    filter: str
    category: Category = "unknown"
    source: str = "sembench"
    meta: dict = field(default_factory=dict, hash=False, compare=False)


@dataclass
class FilterTask:
    """A filter plus the records it is applied to."""

    query: Query
    records: list[Record]

    @property
    def has_ground_truth(self) -> bool:
        return all(r.label is not None for r in self.records)

    @property
    def selectivity(self) -> float | None:
        """Fraction of records that truly match (None if unlabeled)."""
        if not self.records or not self.has_ground_truth:
            return None
        return sum(bool(r.label) for r in self.records) / len(self.records)


PROMPT_TEMPLATE = (
    "Does the following record satisfy this condition?\n"
    "Condition: {filter}\n"
    "Record: {text}\n"
    "Answer with only 'yes' or 'no'."
)


def render_prompt(query: Query, record: Record) -> str:
    """The single prompt shared by every model (proposal 4.1: same prompts)."""
    return PROMPT_TEMPLATE.format(filter=query.filter, text=record.text)
