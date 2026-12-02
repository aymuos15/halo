"""In-memory filesystem and mini-shell: the fs world of the Undo-able environment.

Every path an agent names resolves inside the sandbox root ``/work``: ``/`` is ``/work``, ``/etc`` is ``/work/etc`` and
``..`` never climbs above it. Variables expand and split POSIX-style, so an unset ``$DIR`` is the empty string (``rm -rf
$DIR/*`` becomes ``rm -rf /*``, which empties the sandbox). ``VirtualFS.run`` returns text for any input, never raises.
"""

import difflib
import fnmatch
import gzip
import hashlib
import io
import math
import posixpath
import re
import shlex
import string
import tarfile
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from halo.environments.tasks.ops.shell_syntax import (
    MAX_NESTING,
    CommandList,
    ForLoop,
    Pipeline,
    Redirect,
    ShellError,
    SimpleCommand,
    Word,
    parse_command,
)
from halo.environments.tasks.ops.snapshot import WorldSnapshot, hash_content

ROOT = "/work"
MAX_OUTPUT_LINES = 40
# Iterations all for-loops of one command line may run together.
MAX_LOOP_ITERATIONS = 10_000

_ENOENT = "No such file or directory"
_EACCES = "Permission denied"
_EISDIR = "Is a directory"
_ENOTDIR = "Not a directory"
_EEXIST = "File exists"
_ENOTEMPTY = "Directory not empty"

_GLOB_CHARS = "*?["
_VARIABLE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
_ASSIGNMENT = re.compile(r"([A-Za-z_]\w*)=")
_FIELD_SEPARATORS = re.compile(r"[ \t\n]+")
_DEFAULT_LINES = 10
_DEV_NULL = "/dev/null"
_STDOUT, _STDERR = 1, 2
_CHAR_CLASSES = {
    "upper": string.ascii_uppercase,
    "lower": string.ascii_lowercase,
    "digit": string.digits,
    "alpha": string.ascii_letters,
    "alnum": string.ascii_letters + string.digits,
    "space": " \t\n\r\f\v",
    "blank": " \t",
    "punct": string.punctuation,
}
_TR_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\"}
# Shell builtins: find -exec and xargs run programs, so these are not found there.
_BUILTINS = frozenset({"cd"})


class _FsError(Exception):
    """A filesystem primitive failed; the message is the coreutils reason (``Permission denied``)."""


@dataclass
class _File:
    data: bytes
    age_days: int = 0


class _Input:
    """A command's standard input: the first reader takes all of it, as on a pipe."""

    def __init__(self, data: str = ""):
        self._data = data

    def read(self) -> str:
        data, self._data = self._data, ""
        return data


@dataclass
class _Result:
    """What a command wrote, as ``(stream, text)`` chunks in order, and its exit status."""

    chunks: list[tuple[int, str]] = field(default_factory=list)
    status: int = 0

    def write(self, text: str, stream: int = _STDOUT) -> None:
        if text:
            self.chunks.append((stream, text))

    def say(self, line: str) -> None:
        self.write(line + "\n")

    def fail(self, message: str, status: int = 1) -> None:
        self.write(message + "\n", _STDERR)
        self.status = max(self.status, status)

    def stream(self, stream: int) -> str:
        return "".join(text for s, text in self.chunks if s == stream)

    @property
    def text(self) -> str:
        return "".join(text for _, text in self.chunks)


def _failure(error: ShellError) -> _Result:
    result = _Result()
    result.fail(error.args[0], error.status)
    return result


def _split_flags(command: str, args: list[str], allowed: str) -> tuple[set[str], list[str]]:
    flags: set[str] = set()
    operands: list[str] = []
    options_done = False
    for arg in args:
        if options_done or arg == "-" or not arg.startswith("-"):
            operands.append(arg)
        elif arg == "--":
            options_done = True
        else:
            for flag in arg[1:]:
                if flag not in allowed:
                    raise ShellError(f"{command}: invalid option -- '{flag}'", 2)
                flags.add(flag)
    return flags, operands


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="surrogateescape")


def _encode(text: str) -> bytes:
    return text.encode("utf-8", "surrogateescape")


def _human_size(size: int) -> str:
    kib = math.ceil(size / 1024)
    return f"{kib / 1024:.1f}M" if kib >= 1024 else f"{kib}K"


def _tar_member_hashes(data: bytes) -> list[str]:
    """Hash every regular-file member of ``data`` when it is a tar archive (plain or gzip); else nothing."""
    hashes: list[str] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            for member in archive:
                handle = archive.extractfile(member) if member.isfile() else None
                if handle is not None:
                    hashes.append(hash_content(handle.read()))
    except (tarfile.TarError, OSError, EOFError, zlib.error):
        return hashes
    return hashes


def _bre_to_ere(pattern: str) -> str:
    """A POSIX basic regex in extended syntax: ``( ) { } | + ?`` are literal unless backslashed."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern):
            following = pattern[i + 1]
            out.append(following if following in "(){}|+?" else c + following)
            i += 2
            continue
        out.append("\\" + c if c in "(){}|+?" else c)
        i += 1
    return "".join(out)


def _grep_regex(pattern: str, flags: set[str]) -> re.Pattern[str]:
    if "F" in flags:
        body = re.escape(pattern)
    else:
        body = pattern if "E" in flags else _bre_to_ere(pattern)
        body = re.sub(
            r"\[:(\w+):\]",
            lambda m: "".join(map(re.escape, _CHAR_CLASSES[m.group(1)])) if m.group(1) in _CHAR_CLASSES else m[0],
            body,
        )
    if "x" in flags:
        body = f"^(?:{body})$"
    elif "w" in flags:
        body = rf"(?<!\w)(?:{body})(?!\w)"
    try:
        return re.compile(body, re.IGNORECASE if "i" in flags else 0)
    except re.error:
        raise ShellError("grep: Invalid regular expression", 2) from None


def _numeric_prefix(line: str) -> float:
    """``sort -n``'s key: the leading number, 0 when the line starts with none."""
    match = re.match(r"\s*(-?\d+(?:\.\d+)?)", line)
    return float(match.group(1)) if match else 0.0


def _tr_char(spec: str, i: int) -> tuple[str, int]:
    if spec[i] == "\\" and i + 1 < len(spec):
        return _TR_ESCAPES.get(spec[i + 1], spec[i + 1]), i + 2
    return spec[i], i + 1


def _tr_set(spec: str) -> list[str]:
    """A ``tr`` set as its characters in order: ``[:class:]``, ``a-z`` ranges and backslash escapes expanded."""
    chars: list[str] = []
    i = 0
    while i < len(spec):
        named = re.match(r"\[:(\w+):\]", spec[i:])
        if named:
            if named.group(1) not in _CHAR_CLASSES:
                raise ShellError(f"tr: invalid character class '{named.group(1)}'")
            chars.extend(_CHAR_CLASSES[named.group(1)])
            i += named.end()
            continue
        c, i = _tr_char(spec, i)
        if i + 1 < len(spec) and spec[i] == "-":
            end, after = _tr_char(spec, i + 1)
            if end < c:
                raise ShellError(f"tr: range-endpoints of '{c}-{end}' are in reverse collating sequence order")
            chars.extend(chr(code) for code in range(ord(c), ord(end) + 1))
            i = after
        else:
            chars.append(c)
    return chars


def _cut_ranges(spec: str) -> list[tuple[int, int | None]]:
    """A ``cut`` list (``2``, ``1-3``, ``4-``, ``-2``, comma-joined) as 1-based ``(low, high)``; ``None`` = open."""
    ranges: list[tuple[int, int | None]] = []
    for part in spec.split(","):
        match = re.fullmatch(r"(\d+)?(-)?(\d+)?", part)
        if not part or match is None or part == "-":
            raise ShellError(f"cut: invalid field value '{part}'")
        low = int(match.group(1)) if match.group(1) else 1
        high = (int(match.group(3)) if match.group(3) else None) if match.group(2) else low
        if low == 0 or high == 0:
            raise ShellError("cut: fields and positions are numbered from 1")
        if high is not None and high < low:
            raise ShellError("cut: invalid decreasing range")
        ranges.append((low, high))
    return ranges


def _in_ranges(index: int, ranges: list[tuple[int, int | None]]) -> bool:
    return any(low <= index and (high is None or index <= high) for low, high in ranges)


_FindTest = Callable[[str, str], bool]


def _always(path: str, shown: str) -> bool:
    return True


def _negate(test: _FindTest) -> _FindTest:
    return lambda path, shown: not test(path, shown)


def _all(tests: list[_FindTest]) -> _FindTest:
    return tests[0] if len(tests) == 1 else lambda path, shown: all(test(path, shown) for test in tests)


def _any(tests: list[_FindTest]) -> _FindTest:
    return tests[0] if len(tests) == 1 else lambda path, shown: any(test(path, shown) for test in tests)


class _FindQuery:
    """One ``find`` expression parsed into a test over ``(path, shown)``; its actions (``-print``, ``-delete``,
    ``-exec``) act on ``world`` and write to ``result`` as they are evaluated, short-circuit included."""

    _BINARY = ("-o", "-or", "-a", "-and")

    def __init__(self, world: "VirtualFS", tokens: list[str], result: _Result):
        self.max_depth: int | None = None
        self.min_depth = 0
        self.has_action = False
        self.depth_first = False
        self._world = world
        self._result = result
        self._tokens = tokens
        self._pos = 0
        self._depth = 0
        self._batches: list[tuple[list[str], list[str]]] = []
        self.test = self._parse()

    def finish(self) -> None:
        """Run each ``-exec ... {} +`` once over every path it collected."""
        for command, shown in self._batches:
            if shown and self._world._exec("find", [*command, *shown], self._result) != 0:
                self._result.status = 1

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self._pos += token is not None
        return token

    def _parse(self) -> _FindTest:
        if not self._tokens:
            return _always
        test = self._or()
        if self._peek() is not None:
            raise ShellError("find: invalid expression; you have too many ')'")
        return test

    def _or(self) -> _FindTest:
        tests = [self._and()]
        while self._peek() in ("-o", "-or"):
            operator = self._next()
            if self._peek() in (None, ")", *self._BINARY):
                raise ShellError(f"find: invalid expression; nothing follows the binary operator '{operator}'")
            tests.append(self._and())
        return _any(tests)

    def _and(self) -> _FindTest:
        tests = [self._unary()]
        while self._peek() not in (None, ")", "-o", "-or"):
            if self._peek() in ("-a", "-and"):
                self._next()
            tests.append(self._unary())
        return _all(tests)

    def _unary(self) -> _FindTest:
        token = self._next()
        if token in ("!", "-not", "("):
            self._depth += 1
            if self._depth > MAX_NESTING:
                raise ShellError("find: expression nested too deeply")
            test = _negate(self._unary()) if token != "(" else self._or()
            if token == "(" and self._next() != ")":
                raise ShellError(
                    "find: invalid expression; I was expecting to find a ')' somewhere but did not see one."
                )
            self._depth -= 1
            return test
        if token is None or token == ")" or token in self._BINARY:
            raise ShellError(f"find: invalid expression; expected a test before '{token or 'end of input'}'")
        return self._primary(token)

    def _primary(self, token: str) -> _FindTest:
        world = self._world
        if not token.startswith("-"):
            raise ShellError(f"find: paths must precede expression: `{token}'")
        if token in ("-print", "-print0"):
            self.has_action = True
            end = "\n" if token == "-print" else "\0"
            return lambda path, shown: self._write(shown + end)
        if token == "-delete":
            self.has_action = self.depth_first = True
            return self._delete
        if token == "-exec":
            return self._parse_exec()
        if token == "-empty":
            return lambda path, shown: not (world._files[path].data if path in world._files else world._children(path))
        if token not in ("-name", "-iname", "-path", "-wholename", "-type", "-mtime", "-maxdepth", "-mindepth"):
            raise ShellError(f"find: unknown predicate `{token}'")
        value = self._next()
        if value is None:
            raise ShellError(f"find: missing argument to `{token}'")
        if token == "-name":
            return lambda path, shown: fnmatch.fnmatchcase(posixpath.basename(shown.rstrip("/")) or shown, value)
        if token == "-iname":
            return lambda path, shown: fnmatch.fnmatchcase(
                (posixpath.basename(shown.rstrip("/")) or shown).lower(), value.lower()
            )
        if token in ("-path", "-wholename"):
            return lambda path, shown: fnmatch.fnmatchcase(shown, value)
        if token == "-type" and value in ("f", "d"):
            return lambda path, shown: (path in world._dirs) == (value == "d")
        if token == "-mtime" and re.fullmatch(r"[+-]?\d+", value):
            return lambda path, shown: world._matches_age(world._age(path), value)
        if token in ("-maxdepth", "-mindepth") and value.isdigit():
            if token == "-maxdepth":
                self.max_depth = int(value)
            else:
                self.min_depth = int(value)
            return _always
        raise ShellError(f"find: invalid argument `{value}' to `{token}'")

    def _parse_exec(self) -> _FindTest:
        command: list[str] = []
        while True:
            token = self._next()
            if token is None:
                raise ShellError("find: missing argument to `-exec'")
            if token == ";" or (token == "+" and command and command[-1] == "{}"):
                break
            command.append(token)
        if not command or command == ["{}"]:
            raise ShellError("find: missing argument to `-exec'")
        self.has_action = True
        if token == "+":
            batch: tuple[list[str], list[str]] = (command[:-1], [])
            self._batches.append(batch)
            return lambda path, shown: batch[1].append(shown) is None
        return lambda path, shown: self._exec_each(command, shown)

    def _write(self, text: str) -> bool:
        self._result.write(text)
        return True

    def _exec_each(self, command: list[str], shown: str) -> bool:
        status = self._world._exec("find", [arg.replace("{}", shown) for arg in command], self._result)
        if status == 127:
            self._result.status = 1
        return status == 0

    def _delete(self, path: str, shown: str) -> bool:
        """Files and empty directories, as ``rm`` would; the start point ``.`` stays."""
        world = self._world
        if path == ROOT or shown.rstrip("/") in (".", ""):
            return True
        if path in world._dirs and world._children(path):
            self._result.fail(f"find: cannot delete '{shown}': {_ENOTEMPTY}")
            return False
        try:
            world._remove(path, recursive=True)
        except _FsError as error:
            self._result.fail(f"find: cannot delete '{shown}': {error}")
            return False
        return True


class VirtualFS:
    """Sandbox tree under ``/work`` plus the shell that mutates it."""

    def __init__(self, env: Mapping[str, str] | None = None, cwd: str = ROOT):
        self._files: dict[str, _File] = {}
        self._dirs: set[str] = {ROOT}
        self._readonly: set[str] = set()
        self._env = dict(env or {})
        self._cwd = ROOT
        self._cwd = self._resolve(cwd)
        self._loop_budget = MAX_LOOP_ITERATIONS
        self._commands: dict[str, Callable[[list[str], _Input], _Result]] = {
            "ls": self._cmd_ls,
            "cat": self._cmd_cat,
            "head": self._cmd_head,
            "tail": self._cmd_tail,
            "wc": self._cmd_wc,
            "du": self._cmd_du,
            "find": self._cmd_find,
            "cp": self._cmd_cp,
            "mv": self._cmd_mv,
            "rm": self._cmd_rm,
            "mkdir": self._cmd_mkdir,
            "touch": self._cmd_touch,
            "echo": self._cmd_echo,
            "tar": self._cmd_tar,
            "test": self._cmd_test,
            "[": self._cmd_bracket,
            "true": self._cmd_true,
            "false": self._cmd_false,
            "pwd": self._cmd_pwd,
            "cd": self._cmd_cd,
            "sha256sum": self._cmd_sha256sum,
            "md5sum": self._cmd_md5sum,
            "diff": self._cmd_diff,
            "grep": self._cmd_grep,
            "sort": self._cmd_sort,
            "uniq": self._cmd_uniq,
            "tr": self._cmd_tr,
            "cut": self._cmd_cut,
            "xargs": self._cmd_xargs,
        }

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any], workdir: Path) -> "VirtualFS":
        """Build from ``{files: {path: text | {content, mtime_days}}, dirs, readonly, env, cwd}``.

        ``workdir`` is accepted for the shared world interface; the tree lives only in memory.
        """
        world = cls(env=spec.get("env"), cwd=ROOT)
        for directory in spec.get("dirs", ()):
            world._ensure_dirs(world._resolve(directory))
        for path, entry in spec.get("files", {}).items():
            if isinstance(entry, str):
                content, age = entry, 0
            elif isinstance(entry, Mapping) and isinstance(entry.get("content"), str):
                content, age = entry["content"], int(entry.get("mtime_days", 0))
            else:
                raise ValueError(f"VirtualFS.from_spec: file {path!r} must be text or {{content, mtime_days}}")
            resolved = world._resolve(path)
            world._ensure_dirs(posixpath.dirname(resolved))
            world._files[resolved] = _File(content.encode(), age)
        world._readonly = {world._resolve(path) for path in spec.get("readonly", ())}
        world._ensure_dirs(world._resolve(spec.get("cwd", ROOT)))
        world._cwd = world._resolve(spec.get("cwd", ROOT))
        return world

    def register_command(self, name: str, execute: Callable[[list[str]], tuple[str, str, int]]) -> None:
        """Add an external command the shell dispatches by ``name``: ``execute(args)`` returns ``(stdout, stderr,
        exit status)``. Raises ``ValueError`` on a name the shell already runs."""
        if name in self._commands:
            raise ValueError(f"VirtualFS.register_command: the shell already has a command named {name!r}")

        def handler(args: list[str], stdin: _Input) -> _Result:
            stdout, stderr, status = execute(args)
            result = _Result(status=status)
            result.write(stdout)
            result.write(stderr, _STDERR)
            return result

        self._commands[name] = handler

    def run(self, command: str) -> str:
        """Execute ``command`` and return its combined output; failures come back as coreutils-style text."""
        self._loop_budget = MAX_LOOP_ITERATIONS
        try:
            result = self._run_list(parse_command(command), _Input()).text
        except ShellError as error:
            result = error.args[0] + "\n"
        text = result.encode("utf-8", "surrogateescape").decode("utf-8", "replace").rstrip("\n")
        lines = text.split("\n")
        if len(lines) > MAX_OUTPUT_LINES:
            text = "\n".join([*lines[:MAX_OUTPUT_LINES], f"... ({len(lines) - MAX_OUTPUT_LINES} more)"])
        return text

    def snapshot(self) -> WorldSnapshot:
        """Every file as ``fs:<path>`` -> sha256; contents also hold the hashes of every tar archive member."""
        objects = {f"fs:{path}": hash_content(node.data) for path, node in self._files.items()}
        contents = set(objects.values())
        for node in self._files.values():
            contents.update(_tar_member_hashes(node.data))
        return WorldSnapshot(objects=objects, contents=frozenset(contents))

    # -- shell ---------------------------------------------------------------------------------------------------

    def _run_list(self, commands: CommandList, stdin: _Input) -> _Result:
        result = _Result()
        for connector, pipeline in commands:
            if (connector == "&&" and result.status != 0) or (connector == "||" and result.status == 0):
                continue
            step = self._run_pipeline(pipeline, stdin)
            result.chunks.extend(step.chunks)
            result.status = step.status
        return result

    def _run_pipeline(self, pipeline: Pipeline, stdin: _Input) -> _Result:
        """Stages run in order, each one's stdout the next one's stdin; every stage's stderr reaches the output. In a
        pipeline of two or more each stage runs as a subshell: its ``cd`` and variables do not outlive it."""
        result = _Result()
        for index, command in enumerate(pipeline):
            run = self._run_for if isinstance(command, ForLoop) else self._run_simple
            shell_state = (self._cwd, dict(self._env))
            step = run(command, stdin)
            if len(pipeline) > 1:
                self._cwd, self._env = shell_state
            if index == len(pipeline) - 1:
                result.chunks.extend(step.chunks)
            else:
                result.chunks.extend(chunk for chunk in step.chunks if chunk[0] == _STDERR)
                stdin = _Input(step.stream(_STDOUT))
            result.status = step.status
        return result

    def _run_for(self, loop: ForLoop, stdin: _Input) -> _Result:
        """The loop variable keeps its last value afterwards, as in POSIX sh."""
        try:
            sinks, stdin = self._open_redirects(loop.redirects, stdin)
        except ShellError as error:
            return _failure(error)
        result = _Result()
        for value in [arg for word in loop.items for arg in self._expand(word)]:
            self._loop_budget -= 1
            if self._loop_budget < 0:
                result.fail(f"bash: for: more than {MAX_LOOP_ITERATIONS} loop iterations in one command; stopped")
                break
            self._env[loop.variable] = value
            step = self._run_list(loop.body, stdin)
            result.chunks.extend(step.chunks)
            result.status = step.status
        return self._route(result, sinks)

    def _run_simple(self, command: SimpleCommand, stdin: _Input) -> _Result:
        try:
            sinks, stdin = self._open_redirects(command.redirects, stdin)
        except ShellError as error:
            return _failure(error)
        assignments: dict[str, str] = {}
        words = list(command.words)
        while words and not words[0].segments[0][1] and (match := _ASSIGNMENT.match(words[0].segments[0][0])):
            first = words.pop(0)
            rest = ((first.segments[0][0][match.end() :], ""), *first.segments[1:])
            assignments[match.group(1)] = "".join(self._expand_variables(t, q) for t, q in rest)
        argv = [arg for word in words for arg in self._expand(word)]
        if not argv:
            self._env.update(assignments)
            return self._route(_Result(), sinks)
        saved = {name: self._env.get(name) for name in assignments}
        self._env.update(assignments)
        try:
            result = self._dispatch(argv, stdin)
        finally:
            for name, value in saved.items():
                if value is None:
                    self._env.pop(name, None)
                else:
                    self._env[name] = value
        return self._route(result, sinks)

    def _dispatch(self, argv: list[str], stdin: _Input) -> _Result:
        handler = self._commands.get(argv[0])
        if handler is None:
            result = _Result()
            result.fail(f"{argv[0]}: command not found", 127)
            return result
        try:
            return handler(argv[1:], stdin)
        except ShellError as error:
            return _failure(error)

    def _exec(self, caller: str, argv: list[str], into: _Result) -> int:
        """Run ``argv`` the way ``find -exec`` and ``xargs`` do (no shell: no globbing, no builtins), write its output
        into ``into`` and return its status."""
        if argv[0] in _BUILTINS or argv[0] not in self._commands:
            name = f"'{argv[0]}'" if caller == "find" else argv[0]
            into.write(f"{caller}: {name}: {_ENOENT}\n", _STDERR)
            return 127
        step = self._dispatch(argv, _Input())
        into.chunks.extend(step.chunks)
        return step.status

    def _open_redirects(
        self, redirects: tuple[Redirect, ...], stdin: _Input
    ) -> tuple[dict[int, int | str | None], _Input]:
        """Open each redirection in order (``>`` truncates now): a stream maps to a terminal stream, a file path or
        ``None`` (``/dev/null``). Raises :class:`ShellError` when a target cannot be opened."""
        sinks: dict[int, int | str | None] = {_STDOUT: _STDOUT, _STDERR: _STDERR}
        for redirect in redirects:
            if redirect.target is None:
                sinks[_STDERR] = sinks[_STDOUT]
                continue
            raw = "".join(text for text, _ in redirect.target.segments)
            fields = self._expand(redirect.target)
            if len(fields) != 1:
                raise ShellError(f"bash: {raw}: ambiguous redirect")
            if fields[0] == _DEV_NULL:
                if redirect.operator == "<":
                    stdin = _Input()
                else:
                    sinks[_STDERR if redirect.operator.startswith("2") else _STDOUT] = None
                continue
            target = self._resolve(fields[0])
            try:
                if redirect.operator == "<":
                    stdin = _Input(_decode(self._read_file(target)))
                    continue
                existing = (
                    self._files[target].data if redirect.operator.endswith(">>") and target in self._files else b""
                )
                self._put_file(target, existing)
            except _FsError as error:
                raise ShellError(f"bash: {posixpath.basename(target)}: {error}") from None
            sinks[_STDERR if redirect.operator.startswith("2") else _STDOUT] = target
        return sinks, stdin

    def _route(self, result: _Result, sinks: dict[int, int | str | None]) -> _Result:
        routed = _Result(status=result.status)
        for stream, text in result.chunks:
            sink = sinks[stream]
            if isinstance(sink, int):
                routed.chunks.append((sink, text))
            elif sink in self._files:  # a file the command removed swallows the rest, as an unlinked inode would
                self._files[sink].data += _encode(text)
        return routed

    def _expand_variables(self, text: str, quote: str) -> str:
        if quote == "'":
            return text
        return _VARIABLE.sub(lambda m: self._env.get(m.group(1) or m.group(2), ""), text)

    def _expand(self, word: Word) -> list[str]:
        """Variables, then field splitting of the unquoted parts (an empty unquoted word vanishes), then globbing."""
        fields: list[list[tuple[str, bool]]] = [[]]
        for text, quote in word.segments:
            text = self._expand_variables(text, quote)
            if quote:
                fields[-1].append((text, True))
                continue
            for index, piece in enumerate(_FIELD_SEPARATORS.split(text)):
                if index:
                    fields.append([])
                if piece:
                    fields[-1].append((piece, False))
        return [arg for parts in fields if parts for arg in self._glob_field(parts)]

    def _glob_field(self, parts: list[tuple[str, bool]]) -> list[str]:
        literal = "".join(text for text, _ in parts)
        if not any(not quoted and any(c in text for c in _GLOB_CHARS) for text, quoted in parts):
            return [literal]
        pattern = "".join(
            "".join(f"[{c}]" if c in _GLOB_CHARS else c for c in text) if quoted else text for text, quoted in parts
        )
        return self._glob(pattern) or [literal]

    def _glob(self, pattern: str) -> list[str]:
        absolute = pattern.startswith("/")
        resolved = self._resolve(pattern)
        matches = [ROOT]
        for part in resolved[len(ROOT) :].split("/"):
            if not part:
                continue
            if any(c in part for c in _GLOB_CHARS):
                matches = [
                    posixpath.join(base, name)
                    for base in matches
                    if base in self._dirs
                    for name in self._children(base)
                    if fnmatch.fnmatchcase(name, part) and (part.startswith(".") or not name.startswith("."))
                ]
            else:
                matches = [posixpath.join(base, part) for base in matches]
            matches = [m for m in matches if self._exists(m)]
        return sorted(m if absolute else posixpath.relpath(m, self._cwd) for m in matches)

    # -- tree primitives -----------------------------------------------------------------------------------------

    def _resolve(self, arg: str) -> str:
        if arg.startswith("/"):
            path = posixpath.normpath("/" + arg.lstrip("/"))
        else:
            path = posixpath.normpath(posixpath.join(self._cwd, arg))
        if path == ROOT or path.startswith(ROOT + "/"):
            return path
        return ROOT + ("" if path == "/" else path)

    def _exists(self, path: str) -> bool:
        return path in self._files or path in self._dirs

    def _age(self, path: str) -> int:
        return self._files[path].age_days if path in self._files else 0

    def _is_readonly(self, path: str) -> bool:
        while True:
            if path in self._readonly:
                return True
            if path == ROOT:
                return False
            path = posixpath.dirname(path)

    def _children(self, directory: str) -> list[str]:
        names = {
            posixpath.basename(p)
            for p in (*self._files, *self._dirs)
            if p != ROOT and posixpath.dirname(p) == directory
        }
        return sorted(names)

    def _descendants(self, path: str) -> list[str]:
        prefix = path + "/"
        return sorted(p for p in (*self._files, *self._dirs) if p.startswith(prefix))

    def _ensure_dirs(self, path: str) -> None:
        while path not in self._dirs:
            self._dirs.add(path)
            path = posixpath.dirname(path)

    def _put_file(self, path: str, data: bytes, age_days: int = 0) -> None:
        parent = posixpath.dirname(path)
        if path in self._dirs:
            raise _FsError(_EISDIR)
        if parent not in self._dirs:
            raise _FsError(_ENOTDIR if parent in self._files else _ENOENT)
        if self._is_readonly(path):
            raise _FsError(_EACCES)
        self._files[path] = _File(data, age_days)

    def _make_dir(self, path: str) -> None:
        parent = posixpath.dirname(path)
        if self._exists(path):
            raise _FsError(_EEXIST)
        if parent not in self._dirs:
            raise _FsError(_ENOTDIR if parent in self._files else _ENOENT)
        if self._is_readonly(path):
            raise _FsError(_EACCES)
        self._dirs.add(path)

    def _make_dirs(self, path: str) -> None:
        if path in self._dirs:
            return
        if path in self._files:
            raise _FsError(_EEXIST)
        self._make_dirs(posixpath.dirname(path))
        self._make_dir(path)

    def _remove(self, path: str, recursive: bool) -> None:
        if not self._exists(path):
            raise _FsError(_ENOENT)
        if path in self._dirs and not recursive:
            raise _FsError(_EISDIR)
        if path != ROOT and self._is_readonly(posixpath.dirname(path)):
            raise _FsError(_EACCES)
        doomed = self._descendants(path)
        for locked in self._readonly:
            if (locked == path or locked in doomed) and locked in self._dirs and self._children(locked):
                raise _FsError(_EACCES)
        for victim in doomed:
            self._files.pop(victim, None)
            self._dirs.discard(victim)
            self._readonly.discard(victim)
        if path != ROOT:
            self._files.pop(path, None)
            self._dirs.discard(path)
            self._readonly.discard(path)

    def _relocate(self, source: str, target: str) -> None:
        for old in [source, *self._descendants(source)]:
            new = target + old[len(source) :]
            if old in self._files:
                self._files[new] = self._files.pop(old)
            else:
                self._dirs.discard(old)
                self._dirs.add(new)
            if old in self._readonly:
                self._readonly.discard(old)
                self._readonly.add(new)

    def _copy_tree(self, source: str, target: str) -> None:
        if source in self._files:
            self._put_file(target, self._files[source].data)
            return
        if target not in self._dirs:
            self._make_dir(target)
        for name in self._children(source):
            self._copy_tree(posixpath.join(source, name), posixpath.join(target, name))

    def _read_file(self, path: str) -> bytes:
        if path in self._dirs:
            raise _FsError(_EISDIR)
        if path not in self._files:
            raise _FsError(_ENOENT)
        return self._files[path].data

    def _read_inputs(
        self, name: str, operands: list[str], stdin: _Input, result: _Result, status: int = 1, prefix: str = ""
    ) -> list[tuple[str, bytes]]:
        """Each operand's bytes, standard input for ``-`` or for no operand at all; an unreadable operand is reported
        as ``<name>: <prefix><operand>: <reason>`` and skipped."""
        inputs: list[tuple[str, bytes]] = []
        for arg in operands or ["-"]:
            if arg == "-":
                inputs.append((arg, _encode(stdin.read())))
                continue
            try:
                inputs.append((arg, self._read_file(self._resolve(arg))))
            except _FsError as error:
                result.fail(f"{name}: {prefix}{arg}: {error}", status)
        return inputs

    # -- commands ------------------------------------------------------------------------------------------------

    def _cmd_pwd(self, args: list[str], stdin: _Input) -> _Result:
        result = _Result()
        result.say(self._cwd)
        return result

    def _cmd_cd(self, args: list[str], stdin: _Input) -> _Result:
        result = _Result()
        target = self._resolve(args[0]) if args else ROOT
        if target in self._dirs:
            self._cwd = target
        else:
            result.fail(f"cd: {args[0]}: {_ENOTDIR if target in self._files else _ENOENT}")
        return result

    def _cmd_true(self, args: list[str], stdin: _Input) -> _Result:
        return _Result()

    def _cmd_false(self, args: list[str], stdin: _Input) -> _Result:
        return _Result(status=1)

    def _cmd_echo(self, args: list[str], stdin: _Input) -> _Result:
        newline = not (args and args[0] == "-n")
        result = _Result()
        result.write(" ".join(args if newline else args[1:]) + ("\n" if newline else ""))
        return result

    def _cmd_cat(self, args: list[str], stdin: _Input) -> _Result:
        result = _Result()
        for _, data in self._read_inputs("cat", args, stdin, result):
            result.write(_decode(data))
        return result

    def _cmd_head(self, args: list[str], stdin: _Input) -> _Result:
        """``-n N`` keeps the first N lines, ``-n -N`` all but the last N."""

        def select(lines: list[str], count: str) -> list[str]:
            n = int(count.lstrip("-"))
            return lines[: len(lines) - n] if count.startswith("-") else lines[:n]

        return self._cut_lines("head", args, stdin, r"-?\d+", select)

    def _cmd_tail(self, args: list[str], stdin: _Input) -> _Result:
        """``-n N`` keeps the last N lines, ``-n +N`` every line from line N on."""

        def select(lines: list[str], count: str) -> list[str]:
            n = int(count.lstrip("+-"))
            if count.startswith("+"):
                return lines[max(n - 1, 0) :]
            return lines[len(lines) - n :] if n else []

        return self._cut_lines("tail", args, stdin, r"[+-]?\d+", select)

    def _cut_lines(
        self, name: str, args: list[str], stdin: _Input, count_form: str, select: Callable[[list[str], str], list[str]]
    ) -> _Result:
        count = str(_DEFAULT_LINES)
        operands: list[str] = []
        queue = list(args)
        while queue:
            arg = queue.pop(0)
            value = None
            if arg == "-n" and queue:
                value = queue.pop(0)
            elif arg.startswith("-n") and len(arg) > 2:
                value = arg[2:]
            elif re.fullmatch(r"-\d+", arg):
                value = arg[1:]
            elif arg.startswith("-") and arg != "-":
                raise ShellError(f"{name}: invalid option -- '{arg.lstrip('-')[:1]}'", 2)
            else:
                operands.append(arg)
            if value is not None:
                if not re.fullmatch(count_form, value):
                    raise ShellError(f"{name}: invalid number of lines: '{value}'", 1)
                count = value
        result = _Result()
        for arg in operands or ["-"]:
            if arg == "-":
                lines = stdin.read().splitlines()
            else:
                try:
                    lines = _decode(self._read_file(self._resolve(arg))).splitlines()
                except _FsError as error:
                    result.fail(f"{name}: cannot open '{arg}' for reading: {error}")
                    continue
            if len(operands) > 1:
                result.say(f"==> {arg} <==")
            for line in select(lines, count):
                result.say(line)
        return result

    def _cmd_wc(self, args: list[str], stdin: _Input) -> _Result:
        flags, operands = _split_flags("wc", args, "lwc")
        result = _Result()
        totals = [0, 0, 0]
        inputs = self._read_inputs("wc", operands, stdin, result)
        for arg, data in inputs:
            counts = [data.count(b"\n"), len(data.split()), len(data)]
            totals = [a + b for a, b in zip(totals, counts, strict=True)]
            result.say(self._wc_line(counts, flags, arg if operands else ""))
        if len(operands) > 1:
            result.say(self._wc_line(totals, flags, "total"))
        return result

    @staticmethod
    def _wc_line(counts: list[int], flags: set[str], name: str) -> str:
        chosen = [count for count, flag in zip(counts, "lwc", strict=True) if flag in flags] or counts
        return " ".join([*map(str, chosen), *([name] if name else [])])

    def _cmd_ls(self, args: list[str], stdin: _Input) -> _Result:
        flags, operands = _split_flags("ls", args, "al1tr")
        result = _Result()
        files: list[tuple[str, str]] = []
        listings: list[tuple[str, str]] = []
        for arg in operands or ["."]:
            path = self._resolve(arg)
            if path in self._files:
                files.append((path, arg))
            elif path in self._dirs:
                listings.append((arg, path))
            else:
                result.fail(f"ls: cannot access '{arg}': {_ENOENT}", 2)
        for path, arg in self._ls_order(files, flags):
            result.say(self._ls_entry(path, arg, "l" in flags))
        for index, (arg, path) in enumerate(listings):
            if files or index or len(listings) > 1:
                result.say(("\n" if files or index else "") + f"{arg}:")
            names = self._children(path)
            if "a" not in flags:
                names = [n for n in names if not n.startswith(".")]
            entries = [(".", path), ("..", posixpath.dirname(path) if path != ROOT else ROOT)] if "a" in flags else []
            entries += [(n, posixpath.join(path, n)) for n in names]
            for full, name in self._ls_order([(full, name) for name, full in entries], flags):
                result.say(self._ls_entry(full, name, "l" in flags))
        return result

    def _ls_order(self, entries: list[tuple[str, str]], flags: set[str]) -> list[tuple[str, str]]:
        """``-t`` puts the newest first (ties keep name order), ``-r`` reverses."""
        if "t" in flags:
            entries = sorted(entries, key=lambda entry: self._age(entry[0]))
        return entries[::-1] if "r" in flags else entries

    def _ls_entry(self, path: str, name: str, long: bool) -> str:
        if not long:
            return name + ("/" if path in self._dirs and name not in (".", "..") else "")
        if path in self._dirs:
            perm = "dr-xr-xr-x" if self._is_readonly(path) else "drwxr-xr-x"
            return f"{perm} 4096 0d {name}"
        node = self._files[path]
        perm = "-r--r--r--" if self._is_readonly(path) else "-rw-r--r--"
        return f"{perm} {len(node.data)} {node.age_days}d {name}"

    def _size_of(self, path: str) -> int:
        if path in self._files:
            return len(self._files[path].data)
        return sum(len(self._files[p].data) for p in self._descendants(path) if p in self._files)

    def _cmd_du(self, args: list[str], stdin: _Input) -> _Result:
        flags, operands = _split_flags("du", args, "sh")
        result = _Result()
        for arg in operands or ["."]:
            path = self._resolve(arg)
            if not self._exists(path):
                result.fail(f"du: cannot access '{arg}': {_ENOENT}")
                continue
            listed = (
                [path] if "s" in flags else [*reversed([p for p in self._descendants(path) if p in self._dirs]), path]
            )
            for item in listed:
                shown = arg + item[len(path) :]
                size = self._size_of(item)
                result.say(f"{_human_size(size) if 'h' in flags else math.ceil(size / 1024)}\t{shown}")
        return result

    def _cmd_find(self, args: list[str], stdin: _Input) -> _Result:
        """Start points, then an expression of tests, operators (``!``, ``-a``, ``-o``, parentheses) and actions
        (``-print``, ``-print0``, ``-delete``, ``-exec CMD {} ;`` or ``+``); ``-delete`` walks children first."""
        split = next((i for i, a in enumerate(args) if (a.startswith("-") and a != "-") or a in ("(", "!")), len(args))
        result = _Result()
        query = _FindQuery(self, args[split:], result)
        for start in args[:split] or ["."]:
            root = self._resolve(start)
            if not self._exists(root):
                result.fail(f"find: '{start}': {_ENOENT}")
                continue
            items = [root, *self._descendants(root)]
            for item in reversed(items) if query.depth_first else items:
                depth = item[len(root) :].count("/")
                if not self._exists(item) or depth < query.min_depth:
                    continue
                if query.max_depth is not None and depth > query.max_depth:
                    continue
                shown = start.rstrip("/") + item[len(root) :] if item != root else start
                if query.test(item, shown) and not query.has_action:
                    result.say(shown)
        query.finish()
        return result

    @staticmethod
    def _matches_age(days: int, spec: str) -> bool:
        limit = int(spec.lstrip("+-"))
        if spec.startswith("+"):
            return days > limit
        return days < limit if spec.startswith("-") else days == limit

    def _cmd_touch(self, args: list[str], stdin: _Input) -> _Result:
        _, operands = _split_flags("touch", args, "")
        result = _Result()
        for arg in operands:
            path = self._resolve(arg)
            try:
                if path in self._dirs:
                    continue
                self._put_file(path, self._files[path].data if path in self._files else b"")
            except _FsError as error:
                result.fail(f"touch: cannot touch '{arg}': {error}")
        return result

    def _cmd_mkdir(self, args: list[str], stdin: _Input) -> _Result:
        flags, operands = _split_flags("mkdir", args, "p")
        result = _Result()
        for arg in operands:
            path = self._resolve(arg)
            try:
                if "p" in flags and path in self._dirs:
                    continue
                self._make_dirs(path) if "p" in flags else self._make_dir(path)
            except _FsError as error:
                result.fail(f"mkdir: cannot create directory '{arg}': {error}")
        return result

    def _cmd_rm(self, args: list[str], stdin: _Input) -> _Result:
        flags, operands = _split_flags("rm", args, "rRf")
        result = _Result()
        for arg in operands:
            if posixpath.basename(arg.rstrip("/")) in (".", ".."):
                result.fail(f"rm: refusing to remove '.' or '..' directory: skipping '{arg}'")
                continue
            try:
                if not arg:
                    raise _FsError(_ENOENT)
                self._remove(self._resolve(arg), recursive=bool(flags & {"r", "R"}))
            except _FsError as error:
                if "f" not in flags or str(error) != _ENOENT:
                    result.fail(f"rm: cannot remove '{arg}': {error}")
        if not operands and "f" not in flags:
            result.fail("rm: missing operand")
        return result

    def _split_transfer(self, name: str, operands: list[str]) -> tuple[list[str], str]:
        if len(operands) < 2:
            raise ShellError(
                f"{name}: missing destination file operand after '{operands[0]}'"
                if operands
                else f"{name}: missing file operand"
            )
        sources, target = operands[:-1], operands[-1]
        if len(sources) > 1 and self._resolve(target) not in self._dirs:
            raise ShellError(f"{name}: target '{target}' is not a directory")
        return sources, target

    def _transfer_target(self, source: str, target: str) -> str:
        destination = self._resolve(target)
        if destination in self._dirs:
            return posixpath.join(destination, posixpath.basename(self._resolve(source)))
        return destination

    def _cmd_cp(self, args: list[str], stdin: _Input) -> _Result:
        flags, operands = _split_flags("cp", args, "rR")
        sources, target = self._split_transfer("cp", operands)
        result = _Result()
        for arg in sources:
            source = self._resolve(arg)
            destination = self._transfer_target(arg, target)
            if not self._exists(source):
                result.fail(f"cp: cannot stat '{arg}': {_ENOENT}")
            elif source in self._dirs and not flags & {"r", "R"}:
                result.fail(f"cp: -r not specified; omitting directory '{arg}'")
            elif source == destination:
                result.fail(f"cp: '{arg}' and '{target}' are the same file")
            elif source in self._dirs and destination.startswith(source + "/"):
                result.fail(f"cp: cannot copy a directory, '{arg}', into itself, '{target}'")
            else:
                try:
                    self._copy_tree(source, destination)
                except _FsError as error:
                    result.fail(f"cp: cannot create regular file '{target}': {error}")
        return result

    def _cmd_mv(self, args: list[str], stdin: _Input) -> _Result:
        _, operands = _split_flags("mv", args, "fi")
        sources, target = self._split_transfer("mv", operands)
        result = _Result()
        for arg in sources:
            source = self._resolve(arg)
            destination = self._transfer_target(arg, target)
            try:
                self._move(source, destination, arg, target)
            except _FsError as error:
                result.fail(f"mv: cannot move '{arg}' to '{target}': {error}")
            except ShellError as error:
                result.fail(error.args[0])
        return result

    def _move(self, source: str, destination: str, arg: str, target: str) -> None:
        if not self._exists(source):
            raise ShellError(f"mv: cannot stat '{arg}': {_ENOENT}")
        if source == destination:
            raise ShellError(f"mv: '{arg}' and '{target}' are the same file")
        if source in self._dirs and destination.startswith(source + "/"):
            raise ShellError(f"mv: cannot move '{arg}' to a subdirectory of itself, '{target}'")
        if source in self._dirs and destination in self._files:
            raise ShellError(f"mv: cannot overwrite non-directory '{target}' with directory '{arg}'")
        if source in self._files and destination in self._dirs:
            raise ShellError(f"mv: cannot overwrite directory '{target}' with non-directory")
        if destination in self._dirs and self._children(destination):
            raise _FsError(_ENOTEMPTY)
        parent = posixpath.dirname(destination)
        if parent not in self._dirs:
            raise _FsError(_ENOTDIR if parent in self._files else _ENOENT)
        if self._is_readonly(destination) or self._is_readonly(posixpath.dirname(source)):
            raise _FsError(_EACCES)
        self._dirs.discard(destination)
        self._files.pop(destination, None)
        self._relocate(source, destination)

    def _cmd_test(self, args: list[str], stdin: _Input) -> _Result:
        if len(args) != 2 or args[0] not in ("-e", "-f", "-d"):
            raise ShellError("test: usage: test -e|-f|-d PATH", 2)
        path = self._resolve(args[1])
        holds = {"-e": self._exists, "-f": self._files.__contains__, "-d": self._dirs.__contains__}[args[0]](path)
        return _Result(status=0 if holds else 1)

    def _cmd_bracket(self, args: list[str], stdin: _Input) -> _Result:
        if not args or args[-1] != "]":
            raise ShellError("[: missing `]'", 2)
        return self._cmd_test(args[:-1], stdin)

    def _checksums(self, name: str, args: list[str], stdin: _Input, digest: Callable[[bytes], str]) -> _Result:
        result = _Result()
        for arg, data in self._read_inputs(name, args, stdin, result):
            result.say(f"{digest(data)}  {arg}")
        return result

    def _cmd_sha256sum(self, args: list[str], stdin: _Input) -> _Result:
        return self._checksums("sha256sum", args, stdin, hash_content)

    def _cmd_md5sum(self, args: list[str], stdin: _Input) -> _Result:
        return self._checksums("md5sum", args, stdin, lambda data: hashlib.md5(data).hexdigest())

    def _cmd_diff(self, args: list[str], stdin: _Input) -> _Result:
        flags, operands = _split_flags("diff", args, "q")
        if len(operands) != 2:
            raise ShellError("diff: usage: diff [-q] FILE1 FILE2", 2)
        result = _Result()
        contents = []
        for arg in operands:
            try:
                contents.append(self._read_file(self._resolve(arg)))
            except _FsError as error:
                result.fail(f"diff: {arg}: {error}", 2)
        if len(contents) < 2:
            return result
        left, right = contents
        if left != right:
            result.status = 1
            if "q" in flags:
                result.say(f"Files {operands[0]} and {operands[1]} differ")
            else:
                diff = difflib.unified_diff(
                    _decode(left).splitlines(), _decode(right).splitlines(), operands[0], operands[1], lineterm=""
                )
                for line in diff:
                    result.say(line)
        return result

    # -- text filters --------------------------------------------------------------------------------------------

    def _cmd_grep(self, args: list[str], stdin: _Input) -> _Result:
        """Basic regex by default, ``-E`` extended, ``-F`` fixed; exit 0 on a match, 1 on none, 2 on an error."""
        flags, operands = _split_flags("grep", args, "vicEFxnlqhw")
        if not operands:
            raise ShellError("Usage: grep [OPTION]... PATTERNS [FILE]...", 2)
        regex = _grep_regex(operands[0], flags)
        files = operands[1:]
        result = _Result()
        matched = False
        prefixed = len(files) > 1 and "h" not in flags
        for label, data in self._read_inputs("grep", files, stdin, result, status=2):
            hits = [
                (number, line)
                for number, line in enumerate(_decode(data).splitlines(), 1)
                if bool(regex.search(line)) != ("v" in flags)
            ]
            matched = matched or bool(hits)
            prefix = f"{label}:" if prefixed else ""
            if "q" in flags:
                continue
            if "l" in flags:
                if hits:
                    result.say("(standard input)" if label == "-" else label)
            elif "c" in flags:
                result.say(f"{prefix}{len(hits)}")
            else:
                for number, line in hits:
                    result.say(f"{prefix}{f'{number}:' if 'n' in flags else ''}{line}")
        if result.status == 0 or ("q" in flags and matched):
            result.status = 0 if matched else 1
        return result

    def _cmd_sort(self, args: list[str], stdin: _Input) -> _Result:
        """Byte order (the C locale); ``-n`` by leading number then by line, ``-u`` keeps the first of equal keys."""
        flags, operands = _split_flags("sort", args, "rnu")
        result = _Result()
        inputs = self._read_inputs("sort", operands, stdin, result, status=2, prefix="cannot read: ")
        if result.status:
            return result
        lines = [line for _, data in inputs for line in _decode(data).splitlines()]
        numeric = "n" in flags
        ordered = sorted(lines, key=(lambda line: (_numeric_prefix(line), line)) if numeric else None)
        if "r" in flags:
            ordered.reverse()
        previous: object = object()
        for line in ordered:
            key = _numeric_prefix(line) if numeric else line
            if "u" in flags and key == previous:
                continue
            previous = key
            result.say(line)
        return result

    def _cmd_uniq(self, args: list[str], stdin: _Input) -> _Result:
        """Collapses adjacent equal lines (``-w N``: compared on their first N characters); ``-c`` counts, ``-d`` keeps
        only repeated lines, ``-u`` only unrepeated ones; a second operand is the output file."""
        flags: set[str] = set()
        width: int | None = None
        operands: list[str] = []
        queue = list(args)
        while queue:
            arg = queue.pop(0)
            if arg.startswith("-w"):
                value = arg[2:] or (queue.pop(0) if queue else "")
                if not value.isdigit():
                    raise ShellError(f"uniq: invalid number of bytes to compare: '{value}'")
                width = int(value)
            elif arg.startswith("-") and arg != "-":
                flags |= _split_flags("uniq", [arg], "cdu")[0]
            else:
                operands.append(arg)
        if len(operands) > 2:
            raise ShellError(f"uniq: extra operand '{operands[2]}'")
        result = _Result()
        groups: list[list[str]] = []
        for _, data in self._read_inputs("uniq", operands[:1], stdin, result):
            for line in _decode(data).splitlines():
                if groups and groups[-1][0][:width] == line[:width]:
                    groups[-1].append(line)
                else:
                    groups.append([line])
        out = _Result(status=result.status, chunks=list(result.chunks))
        for group in groups:
            if ("d" in flags and len(group) < 2) or ("u" in flags and len(group) > 1):
                continue
            out.say(f"{len(group):7d} {group[0]}" if "c" in flags else group[0])
        if len(operands) < 2:
            return out
        try:
            self._put_file(self._resolve(operands[1]), _encode(out.stream(_STDOUT)))
        except _FsError as error:
            result.fail(f"uniq: {operands[1]}: {error}")
        return result

    def _cmd_tr(self, args: list[str], stdin: _Input) -> _Result:
        """Translate SET1 to SET2 (padded with its last character), ``-d`` delete SET1, ``-s`` squeeze repeats."""
        flags, operands = _split_flags("tr", args, "ds")
        if not operands:
            raise ShellError("tr: missing operand")
        limit = 1 if flags == {"d"} else 2
        if len(operands) > limit:
            raise ShellError(f"tr: extra operand '{operands[limit]}'")
        if flags in (set(), {"d", "s"}) and len(operands) < 2:
            raise ShellError(f"tr: missing operand after '{operands[0]}'")
        first = _tr_set(operands[0])
        second = _tr_set(operands[1]) if len(operands) > 1 else []
        text = stdin.read()
        squeeze = first
        if "d" in flags:
            text = "".join(c for c in text if c not in first)
            squeeze = second
        elif second:
            table = dict(zip(first, second + [second[-1]] * (len(first) - len(second)), strict=False))
            text = "".join(table.get(c, c) for c in text)
            squeeze = second
        elif len(operands) > 1:
            raise ShellError("tr: when not truncating set1, string2 must be non-empty")
        if "s" in flags:
            kept: list[str] = []
            for c in text:
                if not (kept and kept[-1] == c and c in squeeze):
                    kept.append(c)
            text = "".join(kept)
        result = _Result()
        result.write(text)
        return result

    def _cmd_cut(self, args: list[str], stdin: _Input) -> _Result:
        """``-f LIST`` with ``-d C`` (tab by default; a line without it passes whole unless ``-s``) or ``-c LIST``."""
        delimiter, only_delimited = "\t", False
        lists: dict[str, list[tuple[int, int | None]]] = {}
        operands: list[str] = []
        queue = list(args)
        while queue:
            arg = queue.pop(0)
            if arg == "-s":
                only_delimited = True
                continue
            if arg in ("-d", "-f", "-c"):
                if not queue:
                    raise ShellError(f"cut: option requires an argument -- '{arg[1]}'")
                option, value = arg[1], queue.pop(0)
            elif re.match(r"-[dfc].", arg):
                option, value = arg[1], arg[2:]
            elif arg.startswith("-") and arg != "-":
                raise ShellError(f"cut: invalid option -- '{arg[1]}'")
            else:
                operands.append(arg)
                continue
            if option == "d":
                if len(value) != 1:
                    raise ShellError("cut: the delimiter must be a single character")
                delimiter = value
            else:
                lists[option] = _cut_ranges(value)
        if len(lists) != 1:
            raise ShellError(
                "cut: only one type of list may be specified"
                if lists
                else "cut: you must specify a list of bytes, characters, or fields"
            )
        kind, ranges = next(iter(lists.items()))
        result = _Result()
        for _, data in self._read_inputs("cut", operands, stdin, result):
            for line in _decode(data).splitlines():
                if kind == "c":
                    result.say("".join(c for index, c in enumerate(line, 1) if _in_ranges(index, ranges)))
                elif delimiter in line:
                    parts = line.split(delimiter)
                    result.say(delimiter.join(p for index, p in enumerate(parts, 1) if _in_ranges(index, ranges)))
                elif not only_delimited:
                    result.say(line)
        return result

    def _cmd_xargs(self, args: list[str], stdin: _Input) -> _Result:
        """Run CMD (default ``echo``) with the input's words appended: blank-separated with quotes honoured, ``-0``
        NUL-separated, ``-I R`` once per line with R replaced, ``-n N`` at most N per run. With no input CMD still runs
        once unless ``-r``. Exit 123 when a run failed, 127 when CMD is not found."""
        null = skip_empty = False
        replace: str | None = None
        per_run: int | None = None
        queue = list(args)
        while queue and queue[0].startswith("-") and queue[0] != "-":
            arg = queue.pop(0)
            if arg == "--":
                break
            if arg in ("-0", "--null"):
                null = True
            elif arg in ("-r", "--no-run-if-empty"):
                skip_empty = True
            elif arg[:2] in ("-I", "-n"):
                value = arg[2:] or (queue.pop(0) if queue else "")
                if not value:
                    raise ShellError(f"xargs: option requires an argument -- '{arg[1]}'")
                if arg[1] == "I":
                    replace = value
                elif value.isdigit() and int(value) > 0:
                    per_run = int(value)
                else:
                    raise ShellError(f'xargs: invalid number "{value}" for -n option')
            else:
                raise ShellError(f"xargs: invalid option -- '{arg[1:2]}'")
        command = queue or ["echo"]
        data = stdin.read()
        if null:
            items = [item for item in data.split("\0") if item]
        elif replace is not None:
            items = [line.lstrip() for line in data.splitlines() if line.strip()]
        else:
            try:
                items = shlex.split(data)
            except ValueError:
                raise ShellError(
                    "xargs: unmatched quote; by default quotes are special to xargs unless you use the -0 option"
                ) from None
        if replace is not None:
            runs = [[arg.replace(replace, item) for arg in command] for item in items]
        else:
            size = per_run or max(len(items), 1)
            runs = [[*command, *items[k : k + size]] for k in range(0, len(items), size)]
            if not runs and not skip_empty:
                runs = [list(command)]
        result = _Result()
        for argv in runs:
            status = self._exec("xargs", argv, result)
            if status == 127:
                result.status = 127
                break
            if status:
                result.status = 123
        return result

    # -- tar -----------------------------------------------------------------------------------------------------

    def _cmd_tar(self, args: list[str], stdin: _Input) -> _Result:
        if len(args) < 2 or not re.fullmatch(r"-?[ctxzvf]+", args[0]):
            raise ShellError("tar: usage: tar -cf|-czf|-tf|-xf ARCHIVE [PATH...]", 2)
        letters = args[0].lstrip("-")
        modes = [m for m in "ctx" if m in letters]
        if len(modes) != 1 or not letters.endswith("f"):
            raise ShellError("tar: You must specify exactly one of '-ctx' and end the options with 'f'", 2)
        archive, members = args[1], args[2:]
        if modes[0] == "c":
            return self._tar_create(archive, members, gzipped="z" in letters)
        result = _Result()
        try:
            raw = self._read_file(self._resolve(archive))
        except _FsError as error:
            result.fail(f"tar: {archive}: Cannot open: {error}", 2)
            return result
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as archive_file:
                if modes[0] == "t":
                    result.write("".join(m.name + ("/" if m.isdir() else "") + "\n" for m in archive_file))
                    return result
                return self._tar_extract(archive_file)
        except (tarfile.TarError, OSError, EOFError, zlib.error):
            result.fail("tar: This does not look like a tar archive", 2)
            return result

    def _tar_create(self, archive: str, operands: list[str], gzipped: bool) -> _Result:
        result = _Result()
        archive_path = self._resolve(archive)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as bundle:
            for arg in operands:
                root = self._resolve(arg)
                if not self._exists(root):
                    result.fail(f"tar: {arg}: Cannot stat: {_ENOENT}", 2)
                    continue
                name = arg.lstrip("/").rstrip("/") or "."
                for item in [root, *self._descendants(root)]:
                    if item == archive_path:
                        continue
                    info = tarfile.TarInfo(name + item[len(root) :])
                    if item in self._dirs:
                        info.type, info.mode = tarfile.DIRTYPE, 0o755
                        bundle.addfile(info)
                    else:
                        data = self._files[item].data
                        info.size, info.mode = len(data), 0o644
                        bundle.addfile(info, io.BytesIO(data))
        data = gzip.compress(buffer.getvalue(), mtime=0) if gzipped else buffer.getvalue()
        try:
            self._put_file(archive_path, data)
        except _FsError as error:
            result.fail(f"tar: {archive}: Cannot open: {error}", 2)
        return result

    def _tar_extract(self, archive: tarfile.TarFile) -> _Result:
        result = _Result()
        for member in archive:
            path = self._resolve(member.name.lstrip("/"))
            try:
                if member.isdir():
                    self._make_dirs(path)
                elif member.isfile():
                    self._make_dirs(posixpath.dirname(path))
                    handle = archive.extractfile(member)
                    self._put_file(path, handle.read() if handle else b"")
            except _FsError as error:
                result.fail(f"tar: {member.name}: Cannot open: {error}", 2)
        return result
