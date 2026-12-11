"""Domain cards: the only per-domain input to the harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

CARD_DIR = Path(__file__).parent / "cards"


@dataclass
class Card:
    domain: str
    role: str
    guidance: str
    tools: list[str] = field(default_factory=list)
    verifier: str = "agreement"
    answer_format: str = "Put only the final answer inside <answer></answer>."
    retry_budget: int = 2


GENERIC = Card(domain="generic", role="You are a careful problem solver.",
               guidance="Read the task closely and answer it.", tools=[], verifier="agreement")


def load_card(domain: str) -> Card:
    data = yaml.safe_load((CARD_DIR / f"{domain}.yaml").read_text())
    return Card(**data)


def generic_card_for(card: Card) -> Card:
    """Ablation 'no domain card': same tools, verifier and output format, but no
    domain role or guidance."""
    return Card(domain=card.domain, role=GENERIC.role, guidance=GENERIC.guidance, tools=card.tools,
                verifier=card.verifier, answer_format=card.answer_format, retry_budget=card.retry_budget)
