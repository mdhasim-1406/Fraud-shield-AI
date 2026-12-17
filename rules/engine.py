"""Layer 1: declarative rule engine.

Rules and decision thresholds live in rules/rules.yaml and are hot-reloaded when the file's mtime changes.
Conditions are parsed with `ast` and interpreted by a whitelist walker below; nothing is ever passed to eval().
"""
import ast
import logging
import operator
import os
import tempfile
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Set

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from features.pipeline import RULE_CONTEXT_FIELDS
from schema import TransactionEvent

logger = logging.getLogger("fraudshield.rules")
shadow_logger = logging.getLogger("fraudshield.rules.shadow")

Action = Literal["ALLOW", "STEP_UP", "REVIEW", "BLOCK"]
SEVERITY = {"ALLOW": 0, "STEP_UP": 1, "REVIEW": 2, "BLOCK": 3}
BASE_RULE_FIELDS: Set[str] = set(TransactionEvent.model_fields) | {"model_probability"}

# ---------------------------------------------------------------- safe expression evaluator

_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
        ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class RuleSyntaxError(ValueError):
    pass


def _check(node: ast.AST, allowed: Set[str], names: Set[str]) -> None:
    if isinstance(node, ast.Expression):
        _check(node.body, allowed, names)
    elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        for v in node.values:
            _check(v, allowed, names)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
        _check(node.operand, allowed, names)
    elif isinstance(node, ast.Compare) and all(type(op) in _CMP for op in node.ops):
        for v in [node.left, *node.comparators]:
            _check(v, allowed, names)
    elif isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        _check(node.left, allowed, names)
        _check(node.right, allowed, names)
    elif isinstance(node, ast.Name):
        if node.id not in allowed:
            raise RuleSyntaxError(f"unknown field '{node.id}'")
        names.add(node.id)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool, type(None))):
        pass
    elif isinstance(node, (ast.List, ast.Tuple)) and all(isinstance(e, ast.Constant) for e in node.elts):
        pass
    else:
        raise RuleSyntaxError(f"disallowed syntax: {type(node).__name__}")


def _eval(node: ast.AST, ctx: Dict[str, Any]) -> Any:
    if isinstance(node, ast.BoolOp):  # three-valued: None = unknown (missing data), so `not` never turns it into a match
        vals = [_eval(v, ctx) for v in node.values]
        known = [bool(v) for v in vals if v is not None]
        if isinstance(node.op, ast.And):
            return False if False in known else (None if len(known) < len(vals) else True)
        return True if True in known else (None if len(known) < len(vals) else False)
    if isinstance(node, ast.UnaryOp):
        val = _eval(node.operand, ctx)
        if val is None:
            return None
        return (not val) if isinstance(node.op, ast.Not) else -val
    if isinstance(node, ast.Compare):
        left = _eval(node.left, ctx)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval(comp, ctx)
            if left is None or right is None:  # missing optional values are unknown, never a match (SQL-style)
                return None
            if not _CMP[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left, ctx), _eval(node.right, ctx)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Div) and right == 0:
            return None
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.Name):
        if node.id not in ctx:
            raise KeyError(f"rule context is missing field '{node.id}'")
        value = ctx[node.id]
        return None if isinstance(value, float) and pd.isna(value) else value
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [e.value for e in node.elts]
    raise RuleSyntaxError(f"disallowed syntax: {type(node).__name__}")  # unreachable after _check


@dataclass(frozen=True)
class Condition:
    source: str
    names: frozenset
    tree: ast.Expression

    def __call__(self, ctx: Dict[str, Any]) -> bool:
        result = _eval(self.tree.body, ctx)
        return False if result is None else bool(result)


def _anomaly_only(node: ast.AST) -> bool:
    """True when the condition can fire from anomaly_score alone (e.g. `anomaly_score > 0.8 or amount > 1e12`)."""
    if isinstance(node, ast.BoolOp):
        parts = [_anomaly_only(v) for v in node.values]
        return all(parts) if isinstance(node.op, ast.And) else any(parts)
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    return names == {"anomaly_score"}


def compile_condition(source: str, allowed: Optional[Set[str]] = None) -> Condition:
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as e:
        raise RuleSyntaxError(f"cannot parse condition {source!r}: {e.msg}") from None
    names: Set[str] = set()
    _check(tree, allowed if allowed is not None else BASE_RULE_FIELDS, names)
    return Condition(source, frozenset(names), tree)


# ---------------------------------------------------------------- rule file schema

class RuleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_\-]+$")
    name: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    action: Action
    mode: Literal["ACTIVE", "SHADOW"]
    owner: str = Field(min_length=1)
    expires_at: date
    priority: int = Field(ge=0)
    description: Optional[str] = None

    def compiled(self, allowed: Set[str]) -> Condition:
        cond = compile_condition(self.condition, allowed)
        if self.mode == "ACTIVE" and any(name.startswith(("entity_", "graph_")) for name in cond.names):
            raise RuleSyntaxError(f"rule {self.id}: graph evidence is SHADOW only")
        # The anomaly score is a model feature, never a standalone live blocker.
        if self.mode == "ACTIVE" and self.action != "ALLOW" and "anomaly_score" in cond.names and _anomaly_only(cond.tree.body):
            raise RuleSyntaxError(f"rule {self.id}: an ACTIVE rule may not act on anomaly_score alone")
        return cond


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_up: float = Field(gt=0, lt=1)
    review: float = Field(gt=0, lt=1)
    block: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> "Thresholds":
        if not self.step_up < self.review < self.block:
            raise ValueError("thresholds must satisfy step_up < review < block")
        return self


class RulesFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int
    decision_thresholds: Thresholds
    rules: List[RuleSpec] = []

    @field_validator("rules")
    @classmethod
    def _unique_ids(cls, rules: List[RuleSpec]) -> List[RuleSpec]:
        ids = [r.id for r in rules]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate rule ids: {sorted(dupes)}")
        return rules


# ---------------------------------------------------------------- engine

@dataclass
class RuleHit:
    id: str
    name: str
    action: str
    mode: str
    priority: int


@dataclass
class RuleEvaluation:
    active_hits: List[RuleHit] = field(default_factory=list)
    shadow_hits: List[RuleHit] = field(default_factory=list)
    skipped_expired: List[str] = field(default_factory=list)

    @property
    def action(self) -> Optional[str]:
        """Most severe ACTIVE action, or None when no active rule matched."""
        if not self.active_hits:
            return None
        return max((h.action for h in self.active_hits), key=SEVERITY.__getitem__)


def load_rules_file(path: Path, allowed: Set[str]) -> tuple:
    data = yaml.safe_load(Path(path).read_text())
    parsed = RulesFile.model_validate(data)
    compiled = [(spec, spec.compiled(allowed)) for spec in parsed.rules]
    compiled.sort(key=lambda sc: -sc[0].priority)
    return parsed, compiled


class RuleEngine:
    def __init__(self, path: Path, allowed_fields: Optional[Iterable[str]] = None,
                 today: Callable[[], date] = date.today):
        self.path = Path(path)
        self.allowed = set(allowed_fields) if allowed_fields is not None else set(RULE_CONTEXT_FIELDS)
        self.today = today
        self.last_reload_error: Optional[str] = None
        self.shadow_log: deque = deque(maxlen=1000)
        self._mtime = self.path.stat().st_mtime_ns
        self._file, self._compiled = load_rules_file(self.path, self.allowed)  # invalid at startup: raise

    @property
    def thresholds(self) -> Thresholds:
        return self._file.decision_thresholds

    @property
    def specs(self) -> List[RuleSpec]:
        return [spec for spec, _ in self._compiled]

    def maybe_reload(self) -> bool:
        """Reload when the file changed. A bad edit keeps the last good rules and is reported, not hidden."""
        try:
            mtime = self.path.stat().st_mtime_ns
        except OSError as e:  # file deleted/renamed: keep serving the last good rules and say so
            self.last_reload_error = f"{type(e).__name__}: {e}"
            return False
        if mtime == self._mtime:
            return False
        self._mtime = mtime
        try:
            self._file, self._compiled = load_rules_file(self.path, self.allowed)
        except Exception as e:  # noqa: BLE001 - surfaced via last_reload_error and the /rules endpoint
            self.last_reload_error = f"{type(e).__name__}: {e}"
            logger.error("rules reload failed, keeping previous rules: %s", self.last_reload_error)
            return False
        self.last_reload_error = None
        logger.info("rules reloaded: %d rules", len(self._compiled))
        return True

    def evaluate(self, ctx: Dict[str, Any], tx_id: str = "") -> RuleEvaluation:
        self.maybe_reload()
        today = self.today()
        result = RuleEvaluation()
        for spec, cond in self._compiled:
            if spec.expires_at < today:
                result.skipped_expired.append(spec.id)
                continue
            if not cond(ctx):
                continue
            hit = RuleHit(spec.id, spec.name, spec.action, spec.mode, spec.priority)
            if spec.mode == "ACTIVE":
                result.active_hits.append(hit)
            else:
                result.shadow_hits.append(hit)
                self.shadow_log.append({"transaction_id": tx_id, "rule_id": spec.id, "action": spec.action})
                shadow_logger.info("shadow hit rule=%s action=%s tx=%s", spec.id, spec.action, tx_id)
        return result


# ---------------------------------------------------------------- decision + backtest

def model_tier(probability: float, thresholds: Thresholds) -> str:
    if probability >= thresholds.block:
        return "BLOCK"
    if probability >= thresholds.review:
        return "REVIEW"
    if probability >= thresholds.step_up:
        return "STEP_UP"
    return "ALLOW"


def decide(probability: float, thresholds: Thresholds, rules: RuleEvaluation) -> str:
    """Final decision = most severe of the model tier and every ACTIVE rule action. Rules cannot downgrade."""
    candidates = [model_tier(probability, thresholds)] + [h.action for h in rules.active_hits]
    return max(candidates, key=SEVERITY.__getitem__)


def backtest_rule(rule: RuleSpec, df: pd.DataFrame, label_col: str = "fraud_label",
                  allowed: Optional[Set[str]] = None) -> Dict[str, Any]:
    """Replay a rule over historical rows and report its precision / recall / false-positive impact."""
    cond = rule.compiled(allowed if allowed is not None else set(df.columns) | BASE_RULE_FIELDS)
    records = df.to_dict("records")
    flagged = pd.Series([cond(r) for r in records], index=df.index)
    y = df[label_col].astype(bool)
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    fn, tn = int((~flagged & y).sum()), int((~flagged & ~y).sum())
    return {
        "rule_id": rule.id, "rows": len(df), "flagged": tp + fp, "flag_rate": round((tp + fp) / max(len(df), 1), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "fpr": round(fp / (fp + tn), 4) if fp + tn else None,
    }


def append_rule(path: Path, rule: RuleSpec, allowed: Set[str]) -> None:
    """Add a rule to the YAML file atomically after validating the whole resulting file."""
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    data.setdefault("rules", []).append(rule.model_dump(mode="json", exclude_none=True))
    parsed = RulesFile.model_validate(data)
    for spec in parsed.rules:
        spec.compiled(allowed)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".yaml.tmp")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    os.replace(tmp, path)
