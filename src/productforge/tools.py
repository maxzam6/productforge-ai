from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class ToolResult:
    tool: str
    input: dict[str, Any]
    output: Any


class LocalKnowledgeSearch:
    """Deterministic local RAG-like retrieval using weighted token overlap."""

    def __init__(self, knowledge_path: str | Path):
        self.documents = json.loads(Path(knowledge_path).read_text(encoding="utf-8"))

    @staticmethod
    def _tokens(text: str) -> set[str]:
        english = re.findall(r"[a-zA-Z0-9]+", text.lower())
        chinese = [text[i : i + 2] for i in range(max(0, len(text) - 1)) if "\u4e00" <= text[i] <= "\u9fff"]
        return set(english + chinese)

    def search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        query_tokens = self._tokens(query)
        ranked = []
        for doc in self.documents:
            tokens = self._tokens(" ".join([doc["title"], doc["content"], " ".join(doc["tags"])]))
            score = len(query_tokens & tokens) / max(1, len(query_tokens))
            ranked.append({**doc, "retrieval_score": round(score, 3)})
        return sorted(ranked, key=lambda x: x["retrieval_score"], reverse=True)[:top_k]


def calculate_power_plan(capacity_mah: int, device_wh: float, efficiency: float = 0.82) -> dict[str, float]:
    """Estimate usable energy and device recharge count for a 3.7 V battery pack."""
    if capacity_mah <= 0 or device_wh <= 0 or not 0 < efficiency <= 1:
        raise ValueError("capacity_mah/device_wh must be positive and efficiency must be in (0, 1]")
    nominal_wh = capacity_mah / 1000 * 3.7
    usable_wh = nominal_wh * efficiency
    return {
        "nominal_wh": round(nominal_wh, 2),
        "usable_wh": round(usable_wh, 2),
        "estimated_recharges": round(usable_wh / device_wh, 2),
        "efficiency": efficiency,
    }


SCORE_WEIGHTS = {
    "evidence": 20,
    "user_value": 20,
    "differentiation": 15,
    "feasibility": 20,
    "business": 10,
    "risk_control": 15,
}

HARD_GATES = {"evidence": 12, "user_value": 12, "feasibility": 12, "risk_control": 9}


def score_proposal(proposal: dict[str, Any]) -> dict[str, Any]:
    """Deterministic rubric: the LLM cannot directly choose its own passing score."""
    evidence_count = len(proposal.get("evidence", []))
    pain_count = len(proposal.get("user_pains", []))
    features = len(proposal.get("features", []))
    constraints = len(proposal.get("constraints", []))
    risks = len(proposal.get("risks", []))
    tests = len(proposal.get("validation_plan", []))
    metrics = proposal.get("metrics", {})

    dimensions = {
        "evidence": min(20, 5 + evidence_count * 4),
        "user_value": min(20, 6 + pain_count * 4 + (3 if proposal.get("value_proposition") else 0)),
        "differentiation": min(15, 5 + features * 2 + (2 if proposal.get("core_moment") else 0)),
        "feasibility": min(20, 5 + constraints * 3 + (4 if metrics.get("power_plan") else 0)),
        "business": min(10, 3 + (3 if proposal.get("target_price") else 0) + (2 if proposal.get("target_user") else 0)),
        "risk_control": min(15, 3 + risks * 2 + tests * 2),
    }
    total = float(sum(dimensions.values()))
    failed_gates = [name for name, minimum in HARD_GATES.items() if dimensions[name] < minimum]
    severe_issues = len([x for x in proposal.get("critic_issues", []) if x.get("severity") == "high"])
    return {
        "dimensions": dimensions,
        "total": total,
        "failed_gates": failed_gates,
        "severe_issues": severe_issues,
    }

