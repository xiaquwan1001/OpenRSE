"""Small, explicit context packets and source snapshots for delegated tasks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def source_snapshot(workspace: Path) -> dict[str, str]:
    """Hash source bytes, excluding version-control internals and Python caches."""
    excluded = {".git", "__pycache__", ".pytest_cache", ".venv"}
    return {
        str(path.relative_to(workspace)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(workspace.rglob("*"))
        if path.is_file() and not excluded.intersection(path.relative_to(workspace).parts)
    }


def context_packet(goal: str, context: dict[str, Any], output_path: Path, task_id: str,
                   workspace: Path | None = None, call_limit: int | None = None, isolated=False,
                   response_schema: dict[str, Any] | None = None) -> str:
    source_location = "/workspace" if isolated else workspace.resolve().as_posix() if workspace else ""
    submission = "/submission/result.json" if isolated else output_path.as_posix()
    directory = "/submission" if isolated else output_path.parent.as_posix()
    public_context = dict(context)
    typed = response_schema is not None
    if typed:
        # Show one complete schema, not a business schema beside a conflicting
        # generic handoff example which omits its required data.result wrapper.
        public_context.pop("schema", None)
        public_context.pop("required_feasibility_schema_in_data_result", None)
    packet = bounded_context(public_context, str(context.get("role", "")))
    context_json = json.dumps(packet, ensure_ascii=False, default=str, indent=2)
    shape = {"task_id": task_id, "summary": "...", "data": {"files": [], "artifacts": [], "references": []}}
    contract = ""
    if typed:
        shape["data"]["result"] = {}
        business = dict(response_schema)
        definitions = business.pop("$defs", {})
        schema = {"type": "object", "additionalProperties": False,
            "required": ["task_id", "summary", "data"], "properties": {
                "task_id": {"type": "string", "const": task_id}, "summary": {"type": "string"},
                "data": {"type": "object", "required": ["result"], "properties": {
                    **{key: {"type": "array", "items": {"type": "string"}}
                       for key in ("files", "artifacts", "references")}, "result": business}}}}
        if definitions:
            schema["$defs"] = definitions
        contract = "Complete submission JSON schema:\n" + json.dumps(schema, ensure_ascii=False, indent=2) + "\n"
    shape_json = json.dumps(shape, ensure_ascii=False)
    return (
        f"Task ID: {task_id}\nGoal: {goal}\n"
        "Use only the supplied task scope. Finish the delegated task and return to the caller. "
        "Do not launch other agents or start formal training or full validation. "
        "The caller runs formal evaluation after your handoff; use small bounded checks.\n"
        + (f"Provider call limit: {call_limit}. Finish promptly and leave calls for writing, submitting "
           "and correcting your result. The limit is not reset after rejection.\n" if call_limit is not None else "")
        + f"Context:\n{context_json}\n{contract}"
        f"Write your result as UTF-8 JSON to this absolute path: {submission}\n"
        f"Output directory: {directory}\n"
        + (f"Source workspace (initial working directory): {source_location}\n" if workspace else "")
        + "Submission contract version: 2. data.files paths are relative to the source workspace, "
        "even if you cd elsewhere. data.artifacts paths are relative to the output directory. "
        "Absolute paths are accepted only inside the corresponding root. "
        "Do not prefix workspace-relative files with project-root paths or runs/.../workspace/. "
        "Do not list harness/project files in files or artifacts. Use data.references for informational "
        "external/harness citations; these are not validated or counted as task artifacts.\n"
        + ("Each shell starts fresh in /workspace. Use /submission for persistent check artifacts and scratch "
           "work across calls. /tmp lasts a single command. Use relative paths for data.files and data.artifacts. "
           if isolated else "On native Windows with Git Bash, quote paths and use forward slashes (D:/...). ") +
        "Use the task interpreter supplied in context for checks.\n"
        + f'Required JSON shape: {shape_json}. '
        + ('Replace data.result with the complete business object matching properties.data.properties.result above; '
           'the empty object is only a placeholder. Do not flatten business fields into data or data.details. '
           if typed else 'Put any extra facts under data (for example data.details), never in top-level details. ')
        + 'Only task_id, summary and data are allowed at top level. Keep the result compact. '
        'Populate files with actual workspace-relative source files used or modified.\n'
        "All files/artifacts you cite must exist. Only report checks that were actually run. "
        "You can write result.json and submit in one Bash tool call. Chain the successful write to the submission command "
        "with &&. Diagnostic output from the write is allowed. Submission command:\n"
        "openrse_submit\n"
    )


_PRIORITY_KEYS = frozenset({
    "task", "task_id", "goal", "role", "protocol", "protocol_id", "metric",
    "direction", "constraints", "required_checks", "schema", "definition",
    "scenario", "required_feasibility_schema_in_data_result",
})


def _context_size(value):
    return len(json.dumps(value, default=str, ensure_ascii=False))


def bounded_context(context, role, limit=32000):
    """Keep hard constraints intact; bound repeated evidence when the role packet grows."""
    if _context_size(context) <= limit:
        return context
    special_caps = {"excerpt": 1200 if role == "repo_analyzer" else 800,
                    "text": 1200 if role == "repo_analyzer" else 800,
                    "summary": 800, "interpretation": 800, "recommendation": 800}

    def trim(value, key, max_string, max_items, max_keys):
        if isinstance(value, dict):
            entries = list(value.items())
            omitted = 0
            if max_keys is not None and len(entries) > max_keys:
                priority = [item for item in entries if item[0] in _PRIORITY_KEYS]
                rest = [item for item in entries if item[0] not in _PRIORITY_KEYS]
                entries = priority + rest[:max(0, max_keys - len(priority))]
                omitted = len(value) - len(entries)
            result = {}
            for name, item in entries:
                result[name] = trim(item, name, max_string, max_items, max_keys)
            for field, flag in (("excerpt", "excerpt_truncated"), ("text", "truncated")):
                old = value.get(field)
                new = result.get(field)
                if isinstance(old, str) and isinstance(new, str) and len(new) < len(old):
                    result[flag] = True
            if omitted:
                result["_omitted_keys"] = omitted
            return result
        if isinstance(value, list):
            if max_items is None:
                selected = value
            elif key == "memories":
                selected = value[-min(6, max_items):] if max_items else []
            elif key in {"sources", "diagnostics", "feedback"}:
                selected = value[:min(8, max_items)] if max_items else []
            else:
                selected = value[:max_items]
            return [trim(item, "", max_string, max_items, max_keys) for item in selected]
        if isinstance(value, str):
            if key in special_caps:
                cap = special_caps[key] if max_string is None else min(special_caps[key], max_string)
            else:
                cap = max_string
            return value[:cap] if cap is not None and len(value) > cap else value
        return value

    # Progressive caps keep the invariant without discarding identity/constraint keys.
    for max_string, max_items, max_keys in (
        (4000, 64, None), (2000, 32, 256), (1000, 16, 64),
        (400, 8, 32), (120, 4, 16), (0, 0, 8),
    ):
        result = trim(context, "", max_string, max_items, max_keys)
        if _context_size(result) <= limit:
            return result
    # Last-resort compact preview for pathological structures (for example huge keys).
    encoded = json.dumps(result, default=str, ensure_ascii=False)
    budget = max(0, limit - 64)
    while budget > 0:
        candidate = {"truncated": True, "preview": encoded[:budget]}
        if _context_size(candidate) <= limit:
            return candidate
        budget //= 2
    return {"truncated": True}
