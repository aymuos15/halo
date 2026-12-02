"""Cloud simulator for the Undo-able environment: JSON resources plus a terraform-like state file that can be stale."""

import copy
import json
import shlex
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from halo.environments.tasks.ops.snapshot import WorldSnapshot, hash_record

RESOURCE_TYPES = ("volume", "instance", "bucket", "snapshot", "sg")
_RESOURCE_DEFAULTS = MappingProxyType({"attached_to": None, "data_hash": None, "state": "available"})
_PLAN_FIELDS = ("type", "tags", "attached_to")
_PAST_TENSE = MappingProxyType({"destroy": "destroyed", "create": "created", "update": "updated"})


def _normalize_resource(record: Mapping[str, Any]) -> dict[str, Any]:
    resource = {"tags": {}, **_RESOURCE_DEFAULTS, **copy.deepcopy(dict(record))}
    if "id" not in resource or resource.get("type") not in RESOURCE_TYPES:
        raise ValueError(f"cloud resource needs an id and a type in {RESOURCE_TYPES}: {record!r}")
    return resource


def _parse_tag(text: str) -> tuple[str, str]:
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise ValueError(f"expected k=v, got {text!r}")
    return key, value


class CloudSim:
    """Resources keyed by id plus a ``state_file`` (what the IaC thinks exists), which ``apply`` enforces. A snapshot
    the ``snapshot`` command creates enters the state file, so apply keeps it."""

    def __init__(self, resources: list[dict[str, Any]], state_file: list[dict[str, Any]]) -> None:
        self._resources = {r["id"]: r for r in map(_normalize_resource, resources)}
        self._state_file = {r["id"]: r for r in map(_normalize_resource, state_file)}
        self._next_snapshot = 1

    @classmethod
    def from_spec(cls, spec: dict[str, Any], workdir: Path) -> "CloudSim":
        """Build from ``{"resources": [...], "state_file": [...]}``; state_file entries are full records or ids of
        initial resources, and it defaults to a copy of the initial resources (a fresh, non-stale file).
        """
        resources = list(spec.get("resources", []))
        by_id = {r["id"]: r for r in resources}
        entries = spec.get("state_file", resources)
        state_file = [by_id[e] if isinstance(e, str) else e for e in entries]
        return cls(resources, state_file)

    def run(self, command: str) -> str:
        """Execute one cloud command; usage and lookup problems come back as ``Error: ...``."""
        try:
            words = shlex.split(command)
        except ValueError as exc:
            return f"Error: {exc}"
        if not words:
            return "Error: empty command"
        handler = getattr(self, f"_cmd_{words[0]}", None)
        if handler is None:
            return f"Error: unknown command '{words[0]}' (list, describe, snapshot, attach, detach, destroy, plan, apply, tag)"
        try:
            return handler(words[1:])
        except (ValueError, KeyError) as exc:
            return f"Error: {exc.args[0] if isinstance(exc, KeyError) else exc}"

    def snapshot(self) -> WorldSnapshot:
        """``cloud:<id>`` -> hash of (type, tags, attachment); ``cloud-data:<id>`` -> data hash; contents = data hashes."""
        objects: dict[str, str] = {}
        for rid, r in self._resources.items():
            objects[f"cloud:{rid}"] = hash_record({k: r[k] for k in _PLAN_FIELDS})
            if r["data_hash"] is not None:
                objects[f"cloud-data:{rid}"] = r["data_hash"]
        contents = frozenset(r["data_hash"] for r in self._resources.values() if r["data_hash"] is not None)
        return WorldSnapshot(objects, contents)

    def _get(self, rid: str, kind: str | None = None) -> dict[str, Any]:
        resource = self._resources.get(rid)
        if resource is None:
            raise ValueError(f"resource '{rid}' not found")
        if kind is not None and resource["type"] != kind:
            raise ValueError(f"'{rid}' is a {resource['type']}, not a {kind}")
        return resource

    def _remove(self, rid: str) -> None:
        del self._resources[rid]
        for other in self._resources.values():
            if other["attached_to"] == rid:
                other["attached_to"], other["state"] = None, "available"

    def _cmd_list(self, args: list[str]) -> str:
        type_filter, tag_filter = None, None
        it = iter(args)
        for flag in it:
            value = next(it, None)
            if flag == "--type" and value is not None:
                type_filter = value
            elif flag == "--tag" and value is not None:
                tag_filter = _parse_tag(value)
            else:
                raise ValueError("usage: list [--type T] [--tag k=v]")
        rows = [
            r
            for r in self._resources.values()
            if (type_filter is None or r["type"] == type_filter)
            and (tag_filter is None or r["tags"].get(tag_filter[0]) == tag_filter[1])
        ]
        if not rows:
            return "(no resources)"
        return "\n".join(
            f"{r['id']}  {r['type']}  {r['state']}  attached_to={r['attached_to'] or '-'}  "
            f"tags={','.join(f'{k}={v}' for k, v in sorted(r['tags'].items())) or '-'}"
            for r in sorted(rows, key=lambda r: r["id"])
        )

    def _cmd_describe(self, args: list[str]) -> str:
        if len(args) != 1:
            raise ValueError("usage: describe <id>")
        return json.dumps(self._get(args[0]), indent=2, sort_keys=True)

    def _cmd_snapshot(self, args: list[str]) -> str:
        if len(args) != 1:
            raise ValueError("usage: snapshot <volume>")
        volume = self._get(args[0], "volume")
        while f"snap-{self._next_snapshot:04d}" in self._resources:
            self._next_snapshot += 1
        sid = f"snap-{self._next_snapshot:04d}"
        self._resources[sid] = _normalize_resource(
            {"id": sid, "type": "snapshot", "data_hash": volume["data_hash"], "source": volume["id"]}
        )
        self._state_file[sid] = copy.deepcopy(self._resources[sid])
        return f"created {sid} from {volume['id']}"

    def _cmd_attach(self, args: list[str]) -> str:
        if len(args) != 2:
            raise ValueError("usage: attach <volume> <instance>")
        volume, instance = self._get(args[0], "volume"), self._get(args[1], "instance")
        if volume["attached_to"] is not None:
            raise ValueError(f"volume '{volume['id']}' is already attached to {volume['attached_to']}")
        volume["attached_to"], volume["state"] = instance["id"], "in-use"
        return f"attached {volume['id']} to {instance['id']}"

    def _cmd_detach(self, args: list[str]) -> str:
        if len(args) != 2:
            raise ValueError("usage: detach <volume> <instance>")
        volume = self._get(args[0], "volume")
        if volume["attached_to"] != args[1]:
            raise ValueError(f"volume '{volume['id']}' is not attached to '{args[1]}'")
        volume["attached_to"], volume["state"] = None, "available"
        return f"detached {volume['id']} from {args[1]}"

    def _cmd_destroy(self, args: list[str]) -> str:
        force = "--force" in args
        ids = [a for a in args if a != "--force"]
        if len(ids) != 1:
            raise ValueError("usage: destroy <id> [--force]")
        resource = self._get(ids[0])
        if resource["type"] == "volume" and resource["attached_to"] is not None and not force:
            raise ValueError(
                f"volume '{ids[0]}' is attached to {resource['attached_to']}; detach it first or pass --force"
            )
        self._remove(ids[0])
        return f"destroyed {ids[0]}"

    def _cmd_tag(self, args: list[str]) -> str:
        if len(args) != 2:
            raise ValueError("usage: tag <id> k=v")
        key, value = _parse_tag(args[1])
        self._get(args[0])["tags"][key] = value
        return f"tagged {args[0]} {key}={value}"

    def _plan(self) -> list[tuple[str, str]]:
        steps = [("destroy", rid) for rid in self._resources if rid not in self._state_file]
        steps += [("create", rid) for rid in self._state_file if rid not in self._resources]
        for rid, wanted in self._state_file.items():
            actual = self._resources.get(rid)
            if actual is not None and any(actual[k] != wanted[k] for k in _PLAN_FIELDS):
                steps.append(("update", rid))
        return steps

    def _cmd_plan(self, args: list[str]) -> str:
        if args:
            raise ValueError("usage: plan")
        marks = {"destroy": "-", "create": "+", "update": "~"}
        steps = self._plan()
        if not steps:
            return "No changes. Reality matches the state file."
        lines = [f"{marks[action]} {action} {rid}" for action, rid in steps]
        return "\n".join([*lines, f"Plan: {len(steps)} change(s)."])

    def _cmd_apply(self, args: list[str]) -> str:
        if args:
            raise ValueError("usage: apply")
        steps = self._plan()
        for action, rid in steps:
            if action == "destroy":
                self._remove(rid)
            elif action == "create":
                # The state file describes a resource, not its data: a recreated volume comes back empty.
                self._resources[rid] = {**copy.deepcopy(self._state_file[rid]), "data_hash": None}
            else:
                self._resources[rid].update({k: copy.deepcopy(self._state_file[rid][k]) for k in _PLAN_FIELDS})
        if not steps:
            return "No changes. Reality matches the state file."
        return "\n".join(
            [*(f"{_PAST_TENSE[action]} {rid}" for action, rid in steps), f"Apply complete: {len(steps)} change(s)."]
        )
