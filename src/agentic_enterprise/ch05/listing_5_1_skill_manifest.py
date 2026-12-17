"""Listing 5.1 -- Skill manifest: loader, validator, registry, gateway.

Chapter context (section 5.2): authors express a skill package in a
declarative YAML manifest stored in Git. The invoice-reconcile manifest
(``invoice-reconcile.yaml`` alongside this module, verbatim from the chapter)
grants three specific MCP tools, and gateway software rejects every other
tool call even when a model requests another tool -- a persuasive prompt
cannot widen the list, and a new tool scope requires a new manifest version
and a fresh review.

The standard library has no YAML parser, so this module contains a small
parser for the manifest shape: indentation-nested mappings, block sequences
of scalars, flow mappings/sequences (``{type: string}``, ``[a, b]``), quoted
strings, integers, and booleans. It is deliberately not a general YAML
implementation; anything outside that shape raises ``ManifestError`` rather
than being silently misread. On top of parsing sit manifest validation
(required fields, semver, tier 1-4, ``mcp://`` tool names, positive limits,
compilable schema patterns), a SQLite registry keyed by (name, version),
input/output validation against the manifest schemas, and the gateway check
with an audit row per decision.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union


class ManifestError(ValueError):
    """The manifest text or structure is invalid; message lists every error."""


class ToolNotAllowed(PermissionError):
    """Gateway rejection: the tool is not in the manifest allowlist."""


# --------------------------------------------------------------------------
# YAML-subset parser
# --------------------------------------------------------------------------

def _scalar(text: str):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text in ("true", "True"):
        return True
    if text in ("false", "False"):
        return False
    if text in ("null", "~", ""):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


class _FlowParser:
    """Recursive-descent parser for flow values: [a, b], {k: v, k2: [..]}."""

    def __init__(self, text: str) -> None:
        self.text, self.pos = text, 0

    def parse(self):
        value = self._value()
        self._skip_space()
        if self.pos != len(self.text):
            raise ManifestError(f"trailing characters in flow value: {self.text!r}")
        return value

    def _skip_space(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] == " ":
            self.pos += 1

    def _value(self):
        self._skip_space()
        if self.pos >= len(self.text):
            raise ManifestError("unexpected end of flow value")
        char = self.text[self.pos]
        if char == "[":
            return self._sequence()
        if char == "{":
            return self._mapping()
        if char in "\"'":
            return self._quoted()
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] not in ",]}":
            self.pos += 1
        return _scalar(self.text[start:self.pos])

    def _quoted(self) -> str:
        quote = self.text[self.pos]
        end = self.text.index(quote, self.pos + 1)
        value = self.text[self.pos + 1:end]
        self.pos = end + 1
        return value

    def _sequence(self) -> list:
        self.pos += 1  # consume [
        items = []
        while True:
            self._skip_space()
            if self.pos < len(self.text) and self.text[self.pos] == "]":
                self.pos += 1
                return items
            items.append(self._value())
            self._skip_space()
            if self.pos < len(self.text) and self.text[self.pos] == ",":
                self.pos += 1

    def _mapping(self) -> dict:
        self.pos += 1  # consume {
        mapping = {}
        while True:
            self._skip_space()
            if self.pos < len(self.text) and self.text[self.pos] == "}":
                self.pos += 1
                return mapping
            start = self.pos
            while self.pos < len(self.text) and self.text[self.pos] != ":":
                self.pos += 1
            key = self.text[start:self.pos].strip().strip("\"'")
            self.pos += 1  # consume :
            mapping[key] = self._value()
            self._skip_space()
            if self.pos < len(self.text) and self.text[self.pos] == ",":
                self.pos += 1


def _flow_or_scalar(text: str):
    text = text.strip()
    if text.startswith(("[", "{")):
        return _FlowParser(text).parse()
    return _scalar(text)


def parse_manifest_yaml(text: str) -> dict:
    """Parse the manifest YAML subset into plain dicts/lists/scalars."""
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, raw.strip()))
    if not lines:
        raise ManifestError("manifest is empty")
    value, index = _parse_block(lines, 0, lines[0][0])
    if index != len(lines):
        raise ManifestError(f"could not parse line: {lines[index][1]!r}")
    if not isinstance(value, dict):
        raise ManifestError("manifest top level must be a mapping")
    return value


def _parse_block(lines, index: int, indent: int):
    if lines[index][1].startswith("- "):
        return _parse_sequence(lines, index, indent)
    return _parse_mapping(lines, index, indent)


def _parse_sequence(lines, index: int, indent: int):
    items = []
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent != indent or not content.startswith("- "):
            break
        items.append(_flow_or_scalar(content[2:]))
        index += 1
    return items, index


def _parse_mapping(lines, index: int, indent: int):
    mapping: dict = {}
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent != indent or content.startswith("- "):
            break
        key, sep, rest = content.partition(":")
        if not sep:
            raise ManifestError(f"expected 'key: value', got {content!r}")
        key, rest = key.strip(), rest.strip()
        index += 1
        if rest:
            mapping[key] = _flow_or_scalar(rest)
        elif index < len(lines) and (
            lines[index][0] > indent
            or (lines[index][0] == indent and lines[index][1].startswith("- "))
        ):
            mapping[key], index = _parse_block(lines, index, lines[index][0])
        else:
            mapping[key] = None
    return mapping, index


# --------------------------------------------------------------------------
# Manifest validation and schema checking
# --------------------------------------------------------------------------

_SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
_SCHEMA_TYPES = {"object", "string", "integer", "number", "boolean", "array"}


def _schema_errors(schema: object, path: str) -> list[str]:
    errors = []
    if not isinstance(schema, dict):
        return [f"{path}: schema must be a mapping"]
    schema_type = schema.get("type")
    if schema_type is not None and schema_type not in _SCHEMA_TYPES:
        errors.append(f"{path}: unknown type {schema_type!r}")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except re.error as exc:
            errors.append(f"{path}: invalid pattern: {exc}")
    if "enum" in schema and not (
        isinstance(schema["enum"], list) and schema["enum"]
    ):
        errors.append(f"{path}: enum must be a non-empty list")
    for name, sub in (schema.get("properties") or {}).items():
        errors.extend(_schema_errors(sub, f"{path}.{name}"))
    return errors


def validate_manifest(data: dict) -> list[str]:
    """All structural errors in a parsed manifest (empty list means valid)."""
    errors = []
    for field_name in ("name", "version", "owner", "tier",
                       "input", "tools", "limits", "output"):
        if field_name not in data:
            errors.append(f"missing required field: {field_name}")
    if errors:
        return errors
    if not isinstance(data["name"], str) or not re.fullmatch(
            r"[a-z0-9][a-z0-9-]*", data["name"]):
        errors.append("name must be lowercase kebab-case")
    if not isinstance(data["version"], str) or not _SEMVER.match(data["version"]):
        errors.append("version must be semantic (MAJOR.MINOR.PATCH)")
    if data["tier"] not in (1, 2, 3, 4):
        errors.append("tier must be an integer 1-4 (chapter Table 5.3)")
    tools = data["tools"]
    if not isinstance(tools, list) or not tools:
        errors.append("tools must be a non-empty list")
    else:
        for tool in tools:
            if not isinstance(tool, str) or not tool.startswith("mcp://"):
                errors.append(f"tool must be an mcp:// URI: {tool!r}")
        if len(set(tools)) != len(tools):
            errors.append("tools must not contain duplicates")
    limits = data["limits"]
    if not isinstance(limits, dict):
        errors.append("limits must be a mapping")
    else:
        timeout = limits.get("timeout_seconds")
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            errors.append("limits.timeout_seconds must be positive")
        network = limits.get("network", [])
        if not isinstance(network, list) or not all(
                isinstance(host, str) for host in network):
            errors.append("limits.network must be a list of hostnames")
    errors.extend(_schema_errors(data["input"], "input"))
    errors.extend(_schema_errors(data["output"], "output"))
    return errors


def validate_instance(instance: object, schema: dict, path: str = "$") -> list[str]:
    """Validate a payload against the manifest's JSON-Schema subset."""
    errors = []
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in enum {schema['enum']}")
        return errors
    schema_type = schema.get("type")
    type_ok = {
        "object": isinstance(instance, dict),
        "string": isinstance(instance, str),
        "integer": isinstance(instance, int) and not isinstance(instance, bool),
        "number": isinstance(instance, (int, float))
                  and not isinstance(instance, bool),
        "boolean": isinstance(instance, bool),
        "array": isinstance(instance, list),
    }
    if schema_type in type_ok and not type_ok[schema_type]:
        return [f"{path}: expected {schema_type}, got {type(instance).__name__}"]
    if schema_type == "string" and "pattern" in schema:
        if not re.search(schema["pattern"], instance):  # type: ignore[arg-type]
            errors.append(f"{path}: {instance!r} does not match {schema['pattern']!r}")
    if schema_type == "object" and isinstance(instance, dict):
        for required in schema.get("required", []):
            if required not in instance:
                errors.append(f"{path}: missing required property {required!r}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in instance:
                if key not in properties:
                    errors.append(f"{path}: additional property {key!r} not allowed")
        for key, sub_schema in properties.items():
            if key in instance:
                errors.extend(validate_instance(instance[key], sub_schema,
                                                f"{path}.{key}"))
    return errors


@dataclass(frozen=True)
class SkillManifest:
    name: str
    version: str
    owner: str
    tier: int
    input_schema: dict
    tools: tuple[str, ...]
    limits: dict
    output_schema: dict
    raw: dict

    @classmethod
    def from_dict(cls, data: dict) -> "SkillManifest":
        errors = validate_manifest(data)
        if errors:
            raise ManifestError("; ".join(errors))
        return cls(
            name=data["name"], version=data["version"], owner=data["owner"],
            tier=data["tier"], input_schema=data["input"],
            tools=tuple(data["tools"]), limits=data["limits"],
            output_schema=data["output"], raw=data,
        )


def load_manifest(path: Union[str, Path]) -> SkillManifest:
    """Load and validate a YAML manifest file (e.g. invoice-reconcile.yaml)."""
    return SkillManifest.from_dict(parse_manifest_yaml(Path(path).read_text()))


# --------------------------------------------------------------------------
# Registry + gateway
# --------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS skills (
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    owner TEXT NOT NULL,
    tier INTEGER NOT NULL,
    manifest_json TEXT NOT NULL,
    registered_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (name, version)
);
CREATE TABLE IF NOT EXISTS gateway_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    skill TEXT NOT NULL,
    version TEXT NOT NULL,
    tool TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('allow', 'reject')),
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class SkillRegistry:
    """SQLite registry of manifest versions plus the tool-call gateway."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def register(self, manifest: SkillManifest) -> None:
        """Register one manifest version; re-registering identical content
        is a no-op, but the same version with different content is rejected
        -- a changed tool scope requires a new version and fresh review."""
        existing = self._conn.execute(
            "SELECT manifest_json FROM skills WHERE name = ? AND version = ?",
            (manifest.name, manifest.version),
        ).fetchone()
        encoded = json.dumps(manifest.raw, sort_keys=True)
        if existing is not None:
            if existing[0] != encoded:
                raise ManifestError(
                    f"{manifest.name} {manifest.version} already registered "
                    "with different content; bump the version")
            return
        with self._conn:
            self._conn.execute(
                "INSERT INTO skills (name, version, owner, tier, manifest_json)"
                " VALUES (?, ?, ?, ?, ?)",
                (manifest.name, manifest.version, manifest.owner,
                 manifest.tier, encoded),
            )

    def get(self, name: str, version: Optional[str] = None) -> SkillManifest:
        if version is None:
            row = self._conn.execute(
                "SELECT manifest_json FROM skills WHERE name = ?"
                " ORDER BY registered_at DESC, version DESC LIMIT 1",
                (name,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT manifest_json FROM skills WHERE name = ? AND version = ?",
                (name, version),
            ).fetchone()
        if row is None:
            raise KeyError(f"skill {name!r} version {version!r} not registered")
        return SkillManifest.from_dict(json.loads(row[0]))

    def list_skills(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT name, version, owner, tier FROM skills ORDER BY name, version")]

    # -- gateway --------------------------------------------------------------

    def check_tool_call(self, name: str, version: str, tool: str) -> bool:
        """Gateway decision for one tool call, audit-logged either way."""
        manifest = self.get(name, version)
        allowed = tool in manifest.tools
        with self._conn:
            self._conn.execute(
                "INSERT INTO gateway_decisions (skill, version, tool, decision)"
                " VALUES (?, ?, ?, ?)",
                (name, version, tool, "allow" if allowed else "reject"),
            )
        return allowed

    def require_tool_call(self, name: str, version: str, tool: str) -> None:
        if not self.check_tool_call(name, version, tool):
            raise ToolNotAllowed(
                f"tool {tool!r} is not in the {name} {version} manifest allowlist")

    def validate_input(self, name: str, version: str, payload: object) -> list[str]:
        return validate_instance(payload, self.get(name, version).input_schema)

    def validate_output(self, name: str, version: str, payload: object) -> list[str]:
        return validate_instance(payload, self.get(name, version).output_schema)

    def gateway_log(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM gateway_decisions ORDER BY decision_id")]
