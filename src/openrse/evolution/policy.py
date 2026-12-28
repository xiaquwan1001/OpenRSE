"""Research-model fitting and reusable research rules shared with proposal consumers."""

from pathlib import Path
import hashlib
import json
import math
import re
from openrse.contracts import ObservationSpec
from openrse.contracts import validate_protocol_id


FEATURE_VERSION = "proposal-hash-v1"
FEATURE_COUNT = 66


def descriptor(proposal):
    """Exclude experiment IDs and claimed outcomes from model inputs."""
    if hasattr(proposal, "model_dump"):
        proposal = proposal.model_dump(mode="json")
    if "hypothesis" not in proposal and "change_object" not in proposal:
        return {"action": proposal}
    return {key: proposal.get(key, {}) if key == "action" else proposal.get(key, "")
            for key in ("change_object", "hypothesis", "verification", "action")}


def features(proposal, parent_score):
    """Stable signed hashing supports unseen descriptions without an embedding service."""
    vector = [0.0] * FEATURE_COUNT
    vector[0], vector[1] = 1.0, float(parent_score)
    raw = json.dumps(descriptor(proposal), sort_keys=True, ensure_ascii=False)
    tokens = re.findall(r"[\w]+(?:\.[\d]+)?", raw.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = 2 + int.from_bytes(digest[:4], "big") % (FEATURE_COUNT - 2)
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector[2:]))
    if norm:
        vector[2:] = [value / norm for value in vector[2:]]
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Non-finite research model features")
    return vector


def load_model(ctx, config):
    capability = ctx.capabilities.get("research_model")
    path = capability.artifacts.get("checkpoint") if capability else None
    path = path or config.research_checkpoint
    if not path and capability:
        path = capability.artifacts.get("bootstrap_checkpoint")
    if not path:
        raise ValueError("learned_generation requires a research checkpoint")
    return read_checkpoint(path, ctx.scenario.protocol_id)


def predict(model, action, parent_score):
    if model.get("format_version", 1) == 2:
        value = sum(weight * value for weight, value in zip(model["weights"], features(action, parent_score)))
    else:
        pair = model["weights"].get(json.dumps(action, sort_keys=True), [0.0, 0.0])
        value = pair[0] + pair[1] * parent_score
    if not math.isfinite(value):
        raise ValueError("Invalid research model prediction")
    return value


def fit(rows, protocol):
    import numpy as np

    if not rows or any(row["protocol"] != protocol or row.get("gain") is None for row in rows):
        raise ValueError("Research model requires measured observations from one protocol")
    x = np.array([features(row.get("proposal") or row["action"], row["parent_score"]) for row in rows])
    y = np.array([row["gain"] for row in rows], dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Non-finite research model targets")
    weights = np.linalg.solve(x.T @ x + 1e-3 * np.eye(FEATURE_COUNT), x.T @ y).tolist()
    return {"format_version": 2, "feature_version": FEATURE_VERSION,
            "protocol": protocol, "weights": weights,
            "training_runs": sorted({row["run"] for row in rows}), "training_count": len(rows)}


def prepare_policy(run_dirs, destination):
    from openrse.store import RunStore
    from openrse.workflow import write_json

    rows = []
    for directory in run_dirs:
        with RunStore(directory, create=False) as store:
            if store.get("status") != "completed":
                raise ValueError("Prepare a policy from completed runs")
            rows.extend(
                {"run": directory.name, "experiment": identifier, **row}
                for identifier, row in store.get("research_observations", {}).items()
                if row["action"] and row["gain"] is not None
            )
    protocols = {row["protocol"] for row in rows}
    if len(protocols) != 1:
        raise ValueError("Require observations from a single shared protocol")
    write_json(destination / "observations.json", rows)
    write_json(destination / "checkpoint.json", fit(rows, protocols.pop()))


def active_rules(services, ctx):
    capability = ctx.capabilities.get("research_tools")
    if capability is None:
        return []
    report_path = capability.artifacts["report"]
    verifier = getattr(services.store, "verify_capability_artifact", None)
    if verifier is not None:
        verifier(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("protocol") != ctx.scenario.protocol_id:
        return []
    if report.get("format_version", 1) == 1:
        if not ctx.champion or report.get("parent") != ctx.champion.code_version:
            return []
        return [{"id": f"{capability.version}-{i}", "kind": "deprioritize",
                 "condition": {"action": action}, "evidence": [str(capability.artifacts["report"])]}
                for i, action in enumerate(report.get("deprioritize", []))]
    if report.get("format_version") != 2 or not isinstance(report.get("rules"), list):
        raise ValueError("Unsupported research rule version")
    rules = report["rules"]
    for rule in rules:
        if (not isinstance(rule, dict) or rule.get("kind") not in {"deprioritize", "require_check"}
                or not rule.get("id") or not rule.get("evidence")
                or not isinstance(rule.get("condition"), dict) or not rule["condition"]
                or set(rule["condition"]) - {"action", "change_object"}
                or rule["kind"] == "require_check" and not rule.get("check")):
            raise ValueError("Invalid research rule; it cannot be activated")
    return rules


def matches(rule, proposal):
    raw = proposal.model_dump(mode="json") if hasattr(proposal, "model_dump") else {"action": proposal}
    return all(raw.get(key) == value for key, value in rule["condition"].items())


def record_use(services, ctx, rules, consumer, **effect):
    if rules:
        services.store.add_event("research_rule_used", {
            "round": ctx.round_id, "version": ctx.capabilities["research_tools"].version,
            "consumer": consumer, "rule_ids": [rule["id"] for rule in rules], **effect})


def prioritize(services, ctx, proposals, consumer):
    rules = [rule for rule in active_rules(services, ctx) if rule["kind"] == "deprioritize"]
    applied = [rule for rule in rules if any(matches(rule, p) for p in proposals)]
    output = sorted(proposals, key=lambda p: any(matches(rule, p) for rule in applied))
    record_use(services, ctx, applied, consumer,
               before=[getattr(p, "proposal_id", p) for p in proposals],
               after=[getattr(p, "proposal_id", p) for p in output])
    return output


def plan_checks(services, request, details):
    rules = [rule for rule in active_rules(services, request.ctx)
             if rule["kind"] == "require_check" and matches(rule, request.proposal)]
    checks = list(dict.fromkeys([*details.checks, *(rule["check"] for rule in rules)]))
    observations = list(details.observations)
    names = {observation.name for observation in observations}
    for rule in rules:
        name = "rule-" + hashlib.sha256(rule["id"].encode("utf-8")).hexdigest()[:16]
        if name not in names:
            if request.ctx.scenario.source_mode == "source":
                from openrse.execution.interfaces import InvalidObservationPlan
                raise InvalidObservationPlan(f"Bind required research rule {name} to an executable observation: {rule['check']}")
            observations.append(ObservationSpec(name=name, kind="intent", question=rule["check"],
                criterion="The recorded failure is reproduced and resolved or ruled out using concrete execution evidence; "
                          "the original hypothesis criteria, evaluation protocol and budget remain unchanged."))
            names.add(name)
    record_use(services, request.ctx, rules, "build_plan", added_checks=[c for c in checks if c not in details.checks])
    return details.model_copy(update={"checks": checks, "observations": observations})


def read_json(path, field):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{field} must be readable UTF-8 JSON: {path}") from exc


def _finite(number):
    return type(number) in (int, float) and math.isfinite(number)


def read_checkpoint(path, protocol):
    model = read_json(path, "research_checkpoint")
    if not isinstance(model, dict):
        raise ValueError("research_checkpoint requires a model object")
    validate_protocol_id(model.get("protocol"), protocol, "research_checkpoint")
    weights = model.get("weights")
    if model.get("format_version", 1) == 2:
        if (model.get("feature_version") != FEATURE_VERSION or not isinstance(weights, list)
                or len(weights) != FEATURE_COUNT or not all(_finite(value) for value in weights)
                or not isinstance(model.get("training_runs"), list) or not model["training_runs"]
                or any(not isinstance(run, str) or not run for run in model["training_runs"])
                or type(model.get("training_count")) is not int or model["training_count"] < 1):
            raise ValueError("Invalid research_checkpoint proposal model weights or provenance")
        return model
    if model.get("format_version", 1) != 1:
        raise ValueError("Unsupported research_checkpoint format version")
    if (not isinstance(weights, dict) or not weights or any(
            not isinstance(pair, list) or len(pair) != 2 or not all(_finite(v) for v in pair)
            for pair in weights.values())):
        raise ValueError("Invalid research_checkpoint action model weights")
    for action in weights:
        try:
            decoded = json.loads(action)
            if not isinstance(decoded, dict) or not decoded or json.dumps(decoded, sort_keys=True) != action:
                raise ValueError("not a canonical action key")
        except ValueError as exc:
            raise ValueError("research_checkpoint has an invalid action key") from exc
    return model


def read_observations(path, protocol):
    rows = read_json(path, "policy_observations")
    if not isinstance(rows, list) or not rows:
        raise ValueError("policy_observations requires a nonempty list of observations")
    common = protocol
    usable = False
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"policy_observations row {index} must be an object")
        validate_protocol_id(row.get("protocol"), common, "policy_observations")
        common = row["protocol"]
        if (not isinstance(row.get("run"), str) or not row["run"].strip()
                or not isinstance(row.get("action"), dict) or not row["action"]
                or "proposal" in row and not isinstance(row["proposal"], dict)
                or not _finite(row.get("parent_score")) or "gain" not in row
                or (row["gain"] is not None and not _finite(row["gain"]))):
            raise ValueError(f"Invalid policy_observations row {index}")
        usable |= row["gain"] is not None
    if not usable:
        raise ValueError("policy_observations contains no measured gain")
    return rows
