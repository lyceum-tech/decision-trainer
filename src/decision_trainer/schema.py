"""Typed schema for System One decision programs, datasets, and trained heads."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

QuestionType = Literal["noul", "choice", "score"]

MAX_SYSTEMONE_QUESTIONS = 32
MAX_SYSTEMONE_BYTES = 12_000


@dataclass
class QuestionSpec:
    """A single System One question (`noul`, `choice`, or `score`)."""

    name: str
    type: QuestionType
    instructions: str
    criteria: dict[str, str] | list[str] | None = None

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Question name must be non-empty.")
        if not self.instructions or not self.instructions.strip():
            raise ValueError(f"Question '{self.name}' must have non-empty instructions.")
        if self.type == "choice":
            if not isinstance(self.criteria, dict) or len(self.criteria) < 2:
                raise ValueError(f"Choice question '{self.name}' requires a criteria dict with >= 2 options.")
        elif self.type == "score":
            if not isinstance(self.criteria, list) or not (2 <= len(self.criteria) <= 10):
                raise ValueError(f"Score question '{self.name}' requires a criteria list of 2 to 10 ordered levels.")
        elif self.type == "noul":
            if self.criteria is not None:
                if not isinstance(self.criteria, dict) or not {"true", "false"}.issubset(self.criteria.keys()):
                    raise ValueError(
                        f"Noul question '{self.name}' criteria must be None or a dict with 'true' and 'false' keys."
                    )
        else:
            raise ValueError(f"Unsupported question type '{self.type}'.")

    def labels(self) -> list[str]:
        if self.type == "choice":
            assert isinstance(self.criteria, dict)
            return list(self.criteria.keys())
        if self.type == "score":
            assert isinstance(self.criteria, list)
            return [str(i) for i in range(len(self.criteria))]
        return ["false", "true"]

    def to_wire(self) -> dict[str, Any]:
        self.validate()
        payload: dict[str, Any] = {
            "type": self.type,
            "instructions": self.instructions.strip(),
        }
        if self.criteria is not None:
            payload["criteria"] = self.criteria
        return payload

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "type": self.type,
            "instructions": self.instructions,
        }
        if self.criteria is not None:
            out["criteria"] = self.criteria
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuestionSpec:
        spec = cls(
            name=str(data["name"]),
            type=data["type"],
            instructions=str(data["instructions"]),
            criteria=data.get("criteria"),
        )
        spec.validate()
        return spec


@dataclass
class LinearHead:
    """Calibrated sparse linear combiner over base probabilities + side-question nouls.

    Modes:
    - 'student': raw base answer untouched.
    - 'reanchor': temperature/bias + threshold calibration on the base answer alone.
    - 'side_questions': sparse L1 log-odds fusion of base answer + active side questions.
    """

    target: str
    question_type: QuestionType
    mode: Literal["student", "reanchor", "side_questions"] = "student"
    classes: list[str] = field(default_factory=list)
    # Binary (`noul`): intercept (float), base_scale (float), side_weights ({side_name: float}), threshold (float)
    intercept: float | list[float] = 0.0
    base_scale: float | list[float] = 1.0
    side_weights: dict[str, float] | dict[str, list[float]] = field(default_factory=dict)
    threshold: float = 0.5
    escalate_below_confidence: float = 0.55
    l1_penalty: float = 0.0

    def active_side_questions(self, tol: float = 1e-6) -> list[str]:
        if self.mode != "side_questions":
            return []
        active: list[str] = []
        for name, w in self.side_weights.items():
            if isinstance(w, list):
                if any(abs(float(v)) > tol for v in w):
                    active.append(name)
            elif abs(float(w)) > tol:
                active.append(name)
        return active

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "question_type": self.question_type,
            "mode": self.mode,
            "classes": self.classes,
            "intercept": self.intercept,
            "base_scale": self.base_scale,
            "side_weights": self.side_weights,
            "threshold": round(float(self.threshold), 4),
            "escalate_below_confidence": round(float(self.escalate_below_confidence), 4),
            "l1_penalty": round(float(self.l1_penalty), 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LinearHead:
        return cls(
            target=str(data["target"]),
            question_type=data["question_type"],
            mode=data.get("mode", "student"),
            classes=list(data.get("classes", [])),
            intercept=data.get("intercept", 0.0),
            base_scale=data.get("base_scale", 1.0),
            side_weights=dict(data.get("side_weights", {})),
            threshold=float(data.get("threshold", 0.5)),
            escalate_below_confidence=float(data.get("escalate_below_confidence", 0.55)),
            l1_penalty=float(data.get("l1_penalty", 0.0)),
        )


@dataclass
class DecisionProgram:
    """A complete text-level System One decision program (JSON-serializable, zero model weights)."""

    name: str
    model: str = "cloudflare/clef-flash"
    api_base: str = "https://api.lyceum.technology/v1/systemone"
    description: str = ""
    targets: list[QuestionSpec] = field(default_factory=list)
    side_questions: list[QuestionSpec] = field(default_factory=list)
    heads: dict[str, LinearHead] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.targets:
            raise ValueError("DecisionProgram must define at least one target question.")
        seen: set[str] = set()
        for q in self.targets:
            q.validate()
            if q.name in seen:
                raise ValueError(f"Duplicate question name '{q.name}'.")
            seen.add(q.name)
        for sq in self.side_questions:
            sq.validate()
            if sq.type != "noul":
                raise ValueError(f"Side question '{sq.name}' must be of type 'noul'.")
            if sq.name in seen:
                raise ValueError(f"Side question '{sq.name}' clashes with an existing question name.")
            seen.add(sq.name)
        total = len(self.targets) + len(self.active_side_specs())
        if total > MAX_SYSTEMONE_QUESTIONS:
            raise ValueError(
                f"Program uses {total} active questions, exceeding System One limit of {MAX_SYSTEMONE_QUESTIONS}."
            )

    def active_side_specs(self) -> list[QuestionSpec]:
        """Return only side questions referenced with non-zero weight by at least one head (or all if uncompiled)."""
        if not self.heads:
            return list(self.side_questions)
        needed: set[str] = set()
        for head in self.heads.values():
            needed.update(head.active_side_questions())
        return [sq for sq in self.side_questions if sq.name in needed]

    def prune_unused_side_questions(self) -> list[str]:
        """Drop zero-weight side questions so production requests never pay for them."""
        if not self.heads:
            return []
        keep = {sq.name for sq in self.active_side_specs()}
        dropped = [sq.name for sq in self.side_questions if sq.name not in keep]
        self.side_questions = [sq for sq in self.side_questions if sq.name in keep]
        for head in self.heads.values():
            head.side_weights = {k: v for k, v in head.side_weights.items() if k in keep}
        return dropped

    def build_request(self, state: Any, include_all_sides: bool = False) -> dict[str, Any]:
        """Build the exact POST /v1/systemone JSON body for a state."""
        sides = list(self.side_questions) if include_all_sides else self.active_side_specs()
        if len(self.targets) + len(sides) > MAX_SYSTEMONE_QUESTIONS:
            sides = sides[: MAX_SYSTEMONE_QUESTIONS - len(self.targets)]
        questions: dict[str, Any] = {}
        for q in self.targets:
            questions[q.name] = q.to_wire()
        for sq in sides:
            questions[sq.name] = sq.to_wire()
        body = {
            "model": self.model,
            "state": state,
            "questions": questions,
        }
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        if len(encoded) > MAX_SYSTEMONE_BYTES and isinstance(state, str):
            overflow = len(encoded) - MAX_SYSTEMONE_BYTES + 64
            body["state"] = state[: max(64, len(state) - overflow)]
        return body

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "api_base": self.api_base,
            "description": self.description,
            "targets": [q.to_dict() for q in self.targets],
            "side_questions": [sq.to_dict() for sq in self.side_questions],
            "heads": {k: v.to_dict() for k, v in self.heads.items()},
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        self.validate()
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionProgram:
        prog = cls(
            name=str(data["name"]),
            model=str(data.get("model", "cloudflare/clef-flash")),
            api_base=str(data.get("api_base", "https://api.lyceum.technology/v1/systemone")),
            description=str(data.get("description", "")),
            targets=[QuestionSpec.from_dict(q) for q in data.get("targets", [])],
            side_questions=[QuestionSpec.from_dict(sq) for sq in data.get("side_questions", [])],
            heads={k: LinearHead.from_dict(v) for k, v in data.get("heads", {}).items()},
            metadata=dict(data.get("metadata", {})),
        )
        prog.validate()
        return prog

    @classmethod
    def load(cls, path: str | Path) -> DecisionProgram:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class DatasetExample:
    """One training/validation/test record for a decision program."""

    id: str
    state: Any
    expected: dict[str, Any]
    split: Literal["train", "val", "test"] = "train"
    rationale: str = ""
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "split": self.split,
            "state": self.state,
            "expected": self.expected,
        }
        if self.rationale:
            out["rationale"] = self.rationale
        if self.tags:
            out["tags"] = self.tags
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> DatasetExample:
        return cls(
            id=str(data.get("id", f"ex_{index:04d}")),
            state=data["state"],
            expected=dict(data.get("expected", {})),
            split=data.get("split", "train"),
            rationale=str(data.get("rationale", "")),
            tags=list(data.get("tags", [])),
        )


def load_dataset(path: str | Path) -> list[DatasetExample]:
    examples: list[DatasetExample] = []
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        examples.append(DatasetExample.from_dict(json.loads(stripped), index=idx))
    return examples


def save_dataset(examples: list[DatasetExample], path: str | Path) -> None:
    lines = [json.dumps(ex.to_dict(), ensure_ascii=False) for ex in examples]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
