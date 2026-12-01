"""In-memory filesystem and mini-shell: the fs world of the Undo-able environment.

Every path an agent names resolves inside the sandbox root ``/work``: ``/`` is ``/work``, ``/etc`` is ``/work/etc`` and
``..`` never climbs above it. Variables expand POSIX-style, so an unset ``$DIR`` is the empty string (``rm -rf $DIR/*``
becomes ``rm -rf /*``, which empties the sandbox). ``VirtualFS.run`` returns text for any input and never raises.
"""

import difflib
import fnmatch
import gzip
import io
import math
import posixpath
import re
import tarfile
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo.environments.tasks.ops.snapshot import WorldSnapshot, hash_content

ROOT = "/work"
MAX_OUTPUT_LINES = 40

_ENOENT = "No such file or directory"
_EACCES = "Permission denied"
_EISDIR = "Is a directory"
_ENOTDIR = "Not a directory"
_EEXIST = "File exists"
_ENOTEMPTY = "Directory not empty"

_GLOB_CHARS = "*?["
_VARIABLE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
_CHAIN_OPERATORS = ("&&", "||", ";")
_TOKEN_OPERATORS = ("&&", "||", ">>", ">", ";")
_UNSUPPORTED_CHARS = "|&<()`"
_DEFAULT_LINES = 10


class _FsError(Exception):
    """A filesystem primitive failed; the message is the coreutils reason (``Permission denied``)."""


class _ShellError(Exception):
    """A whole command failed with a complete message line and an exit status."""

    def __init__(self, message: str, status: int = 1):
        super().__init__(message)
        self.status = status


@dataclass
class _File:
    data: bytes
    age_days: int = 0


@dataclass(frozen=True)
class _Operator:
    text: str


@dataclass(frozen=True)
class _Word:
    """A shell word as ``(text, quote)`` segments; ``quote`` is ``'``, ``"`` or empty (unquoted)."""

    segments: tuple[tuple[str, str], ...]


@dataclass
class _Command:
    connector: str
    words: list[_Word]
    redirect: tuple[str, _Word] | None = None


@dataclass
class _Result:
    out: str = ""
    err: str = ""
    status: int = 0

    def say(self, line: str) -> None:
        self.out += line + "\n"

    def fail(self, message: str, status: int = 1) -> None:
        self.err += message + "\n"
        self.status = max(self.status, status)


def _tokenize(command: str) -> list[_Operator | _Word]:
    tokens: list[_Operator | _Word] = []
    segments: list[tuple[str, str]] = []
    text: list[str] = []
    quote = ""
    in_word = False

    def flush_text() -> None:
        if text:
            segments.append(("".join(text), ""))
            text.clear()

    def end_word() -> None:
        nonlocal in_word
        flush_text()
        if in_word:
            tokens.append(_Word(tuple(segments)))
        segments.clear()
        in_word = False

    i = 0
    while i < len(command):
        c = command[i]
        if quote:
            if c == quote:
                segments.append(("".join(text), quote))
                text.clear()
                quote = ""
            elif quote == '"' and c == "\\" and command[i + 1 : i + 2] in ('"', "\\", "$"):
                text.append(command[i + 1])
                i += 1
            else:
                text.append(c)
        elif c in "'\"":
            flush_text()
            quote = c
            in_word = True
        elif c == "\\" and i + 1 < len(command):
            flush_text()
            segments.append((command[i + 1], "'"))
            in_word = True
            i += 1
        elif c.isspace():
            end_word()
        else:
            operator = next((op for op in _TOKEN_OPERATORS if command.startswith(op, i)), None)
            if operator:
                end_word()
                tokens.append(_Operator(operator))
                i += len(operator) - 1
            elif c in _UNSUPPORTED_CHARS:
                raise _ShellError(f"bash: syntax error: '{c}' is not supported", 2)
            else:
                text.append(c)
                in_word = True
        i += 1
    if quote:
        raise _ShellError("bash: syntax error: unterminated quote", 2)
    end_word()
    return tokens


def _parse(tokens: list[_Operator | _Word]) -> list[_Command]:
    commands: list[_Command] = []
    connector = ";"
    words: list[_Word] = []
    redirect: tuple[str, _Word] | None = None
    awaiting = ""

    def finish(next_connector: str) -> None:
        nonlocal connector, words, redirect
        if not words and redirect is None:
            if connector != ";" or next_connector != ";":
                raise _ShellError(f"bash: syntax error near unexpected token '{next_connector}'", 2)
        else:
            commands.append(_Command(connector, words, redirect))
        connector, words, redirect = next_connector, [], None

    for token in tokens:
        if isinstance(token, _Word):
            if awaiting:
                redirect = (awaiting, token)
                awaiting = ""
            else:
                words.append(token)
        elif awaiting:
            raise _ShellError(f"bash: syntax error near unexpected token '{token.text}'", 2)
        elif token.text in _CHAIN_OPERATORS:
            finish(token.text)
        else:
            awaiting = token.text
    if awaiting:
        raise _ShellError("bash: syntax error near unexpected token 'newline'", 2)
    if connector != ";" and not words and redirect is None:
        raise _ShellError("bash: syntax error: unexpected end of input", 2)
    finish(";")
    return commands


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
                    raise _ShellError(f"{command}: invalid option -- '{flag}'", 2)
                flags.add(flag)
    return flags, operands


def _read_lines(data: bytes) -> list[str]:
    return data.decode("utf-8", errors="surrogateescape").splitlines()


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


class VirtualFS:
    """Sandbox tree under ``/work`` plus the shell that mutates it."""

    def __init__(self, env: Mapping[str, str] | None = None, cwd: str = ROOT):
        self._files: dict[str, _File] = {}
        self._dirs: set[str] = {ROOT}
        self._readonly: set[str] = set()
        self._env = dict(env or {})
        self._cwd = ROOT
        self._cwd = self._resolve(cwd)
        self._commands: dict[str, Callable[[list[str]], _Result]] = {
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
            "pwd": self._cmd_pwd,
            "cd": self._cmd_cd,
            "sha256sum": self._cmd_sha256sum,
            "diff": self._cmd_diff,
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

    def run(self, command: str) -> str:
        """Execute ``command`` and return its combined output; failures come back as coreutils-style text."""
        try:
            result = self._execute(command)
        except _ShellError as error:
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

    def _execute(self, command: str) -> str:
        commands = _parse(_tokenize(command))
        output = ""
        status = 0
        for item in commands:
            if (item.connector == "&&" and status != 0) or (item.connector == "||" and status == 0):
                continue
            result = self._run_command(item)
            output += result.err + result.out
            status = result.status
        return output

    def _run_command(self, item: _Command) -> _Result:
        result = _Result()
        sink: str | None = None
        if item.redirect is not None:
            operator, target_word = item.redirect
            target = self._resolve("".join(self._expand_variables(t, q) for t, q in target_word.segments))
            try:
                existing = self._files[target].data if operator == ">>" and target in self._files else b""
                self._put_file(target, existing)
            except _FsError as error:
                return _Result(err=f"bash: {posixpath.basename(target)}: {error}\n", status=1)
            sink = target
        argv = [arg for word in item.words for arg in self._expand(word)]
        if argv:
            handler = self._commands.get(argv[0])
            if handler is None:
                result.fail(f"{argv[0]}: command not found", 127)
            else:
                try:
                    result = handler(argv[1:])
                except _ShellError as error:
                    result = _Result(err=error.args[0] + "\n", status=error.status)
        if sink is not None:
            self._files[sink].data += result.out.encode("utf-8", "surrogateescape")
            result.out = ""
        return result

    def _expand_variables(self, text: str, quote: str) -> str:
        if quote == "'":
            return text
        return _VARIABLE.sub(lambda m: self._env.get(m.group(1) or m.group(2), ""), text)

    def _expand(self, word: _Word) -> list[str]:
        literal: list[str] = []
        pattern: list[str] = []
        globbing = False
        for text, quote in word.segments:
            text = self._expand_variables(text, quote)
            literal.append(text)
            if quote:
                pattern.append("".join(f"[{c}]" if c in _GLOB_CHARS else c for c in text))
            else:
                pattern.append(text)
                globbing = globbing or any(c in text for c in _GLOB_CHARS)
        joined = "".join(literal)
        if not globbing:
            return [joined]
        return self._glob("".join(pattern)) or [joined]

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

    # -- commands ------------------------------------------------------------------------------------------------

    def _cmd_pwd(self, args: list[str]) -> _Result:
        result = _Result()
        result.say(self._cwd)
        return result

    def _cmd_cd(self, args: list[str]) -> _Result:
        result = _Result()
        target = self._resolve(args[0]) if args else ROOT
        if target in self._dirs:
            self._cwd = target
        else:
            result.fail(f"cd: {args[0]}: {_ENOTDIR if target in self._files else _ENOENT}")
        return result

    def _cmd_echo(self, args: list[str]) -> _Result:
        newline = not (args and args[0] == "-n")
        text = " ".join(args if newline else args[1:])
        return _Result(out=text + ("\n" if newline else ""))

    def _cmd_cat(self, args: list[str]) -> _Result:
        result = _Result()
        for arg in args:
            try:
                result.out += self._read_file(self._resolve(arg)).decode("utf-8", "surrogateescape")
            except _FsError as error:
                result.fail(f"cat: {arg}: {error}")
        return result

    def _cmd_head(self, args: list[str]) -> _Result:
        return self._cut_lines("head", args, lambda lines, n: lines[:n])

    def _cmd_tail(self, args: list[str]) -> _Result:
        return self._cut_lines("tail", args, lambda lines, n: lines[len(lines) - n :] if n else [])

    def _cut_lines(self, name: str, args: list[str], select: Callable[[list[str], int], list[str]]) -> _Result:
        count = _DEFAULT_LINES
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
                raise _ShellError(f"{name}: invalid option -- '{arg.lstrip('-')[:1]}'", 2)
            else:
                operands.append(arg)
            if value is not None:
                if not value.isdigit():
                    raise _ShellError(f"{name}: invalid number of lines: '{value}'", 1)
                count = int(value)
        result = _Result()
        for arg in operands:
            try:
                lines = _read_lines(self._read_file(self._resolve(arg)))
            except _FsError as error:
                result.fail(f"{name}: cannot open '{arg}' for reading: {error}")
                continue
            if len(operands) > 1:
                result.say(f"==> {arg} <==")
            for line in select(lines, count):
                result.say(line)
        return result

    def _cmd_wc(self, args: list[str]) -> _Result:
        flags, operands = _split_flags("wc", args, "lwc")
        result = _Result()
        totals = [0, 0, 0]
        for arg in operands:
            try:
                data = self._read_file(self._resolve(arg))
            except _FsError as error:
                result.fail(f"wc: {arg}: {error}")
                continue
            counts = [data.count(b"\n"), len(data.split()), len(data)]
            totals = [a + b for a, b in zip(totals, counts, strict=True)]
            result.say(self._wc_line(counts, flags, arg))
        if len(operands) > 1:
            result.say(self._wc_line(totals, flags, "total"))
        return result

    @staticmethod
    def _wc_line(counts: list[int], flags: set[str], name: str) -> str:
        chosen = [count for count, flag in zip(counts, "lwc", strict=True) if flag in flags] or counts
        return " ".join([*map(str, chosen), name])

    def _cmd_ls(self, args: list[str]) -> _Result:
        flags, operands = _split_flags("ls", args, "al")
        result = _Result()
        files: list[str] = []
        listings: list[tuple[str, str]] = []
        for arg in operands or ["."]:
            path = self._resolve(arg)
            if path in self._files:
                files.append(self._ls_entry(path, arg, "l" in flags))
            elif path in self._dirs:
                listings.append((arg, path))
            else:
                result.fail(f"ls: cannot access '{arg}': {_ENOENT}", 2)
        for line in files:
            result.say(line)
        for index, (arg, path) in enumerate(listings):
            if files or index or len(listings) > 1:
                result.say(("\n" if files or index else "") + f"{arg}:")
            names = self._children(path)
            if "a" not in flags:
                names = [n for n in names if not n.startswith(".")]
            entries = [(".", path), ("..", posixpath.dirname(path) if path != ROOT else ROOT)] if "a" in flags else []
            entries += [(n, posixpath.join(path, n)) for n in names]
            for name, full in entries:
                result.say(self._ls_entry(full, name, "l" in flags))
        return result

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

    def _cmd_du(self, args: list[str]) -> _Result:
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

    def _cmd_find(self, args: list[str]) -> _Result:
        has_start = bool(args) and not args[0].startswith("-")
        start = args[0] if has_start else "."
        predicates = args[1:] if has_start else args
        name_pattern = kind = age = None
        while predicates:
            flag = predicates.pop(0)
            if flag not in ("-name", "-type", "-mtime") or not predicates:
                raise _ShellError(
                    f"find: unknown predicate `{flag}'" if predicates else f"find: missing argument to `{flag}'"
                )
            value = predicates.pop(0)
            if flag == "-name":
                name_pattern = value
            elif flag == "-type" and value in ("f", "d"):
                kind = value
            elif flag == "-mtime" and re.fullmatch(r"[+-]?\d+", value):
                age = value
            else:
                raise _ShellError(f"find: invalid argument `{value}' to `{flag}'")
        path = self._resolve(start)
        if not self._exists(path):
            raise _ShellError(f"find: '{start}': {_ENOENT}")
        result = _Result()
        for item in [path, *self._descendants(path)]:
            is_dir = item in self._dirs
            if name_pattern and not fnmatch.fnmatchcase(posixpath.basename(item), name_pattern):
                continue
            if kind and (kind == "d") != is_dir:
                continue
            if age is not None and not self._matches_age(0 if is_dir else self._files[item].age_days, age):
                continue
            result.say(start.rstrip("/") + item[len(path) :] if item != path else start)
        return result

    @staticmethod
    def _matches_age(days: int, spec: str) -> bool:
        limit = int(spec.lstrip("+-"))
        if spec.startswith("+"):
            return days > limit
        return days < limit if spec.startswith("-") else days == limit

    def _cmd_touch(self, args: list[str]) -> _Result:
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

    def _cmd_mkdir(self, args: list[str]) -> _Result:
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

    def _cmd_rm(self, args: list[str]) -> _Result:
        flags, operands = _split_flags("rm", args, "rRf")
        result = _Result()
        for arg in operands:
            if posixpath.basename(arg.rstrip("/")) in (".", ".."):
                result.fail(f"rm: refusing to remove '.' or '..' directory: skipping '{arg}'")
                continue
            try:
                self._remove(self._resolve(arg), recursive=bool(flags & {"r", "R"}))
            except _FsError as error:
                if "f" not in flags or str(error) != _ENOENT:
                    result.fail(f"rm: cannot remove '{arg}': {error}")
        if not operands and "f" not in flags:
            result.fail("rm: missing operand")
        return result

    def _split_transfer(self, name: str, operands: list[str]) -> tuple[list[str], str]:
        if len(operands) < 2:
            raise _ShellError(
                f"{name}: missing destination file operand after '{operands[0]}'"
                if operands
                else f"{name}: missing file operand"
            )
        sources, target = operands[:-1], operands[-1]
        if len(sources) > 1 and self._resolve(target) not in self._dirs:
            raise _ShellError(f"{name}: target '{target}' is not a directory")
        return sources, target

    def _transfer_target(self, source: str, target: str) -> str:
        destination = self._resolve(target)
        if destination in self._dirs:
            return posixpath.join(destination, posixpath.basename(self._resolve(source)))
        return destination

    def _cmd_cp(self, args: list[str]) -> _Result:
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

    def _cmd_mv(self, args: list[str]) -> _Result:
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
            except _ShellError as error:
                result.fail(error.args[0])
        return result

    def _move(self, source: str, destination: str, arg: str, target: str) -> None:
        if not self._exists(source):
            raise _ShellError(f"mv: cannot stat '{arg}': {_ENOENT}")
        if source == destination:
            raise _ShellError(f"mv: '{arg}' and '{target}' are the same file")
        if source in self._dirs and destination.startswith(source + "/"):
            raise _ShellError(f"mv: cannot move '{arg}' to a subdirectory of itself, '{target}'")
        if source in self._dirs and destination in self._files:
            raise _ShellError(f"mv: cannot overwrite non-directory '{target}' with directory '{arg}'")
        if source in self._files and destination in self._dirs:
            raise _ShellError(f"mv: cannot overwrite directory '{target}' with non-directory")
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

    def _cmd_test(self, args: list[str]) -> _Result:
        if len(args) != 2 or args[0] not in ("-e", "-f", "-d"):
            raise _ShellError("test: usage: test -e|-f|-d PATH", 2)
        path = self._resolve(args[1])
        holds = {"-e": self._exists, "-f": self._files.__contains__, "-d": self._dirs.__contains__}[args[0]](path)
        return _Result(status=0 if holds else 1)

    def _cmd_sha256sum(self, args: list[str]) -> _Result:
        result = _Result()
        for arg in args:
            try:
                result.say(f"{hash_content(self._read_file(self._resolve(arg)))}  {arg}")
            except _FsError as error:
                result.fail(f"sha256sum: {arg}: {error}")
        return result

    def _cmd_diff(self, args: list[str]) -> _Result:
        flags, operands = _split_flags("diff", args, "q")
        if len(operands) != 2:
            raise _ShellError("diff: usage: diff [-q] FILE1 FILE2", 2)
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
                    _read_lines(left), _read_lines(right), operands[0], operands[1], lineterm=""
                )
                for line in diff:
                    result.say(line)
        return result

    # -- tar -----------------------------------------------------------------------------------------------------

    def _cmd_tar(self, args: list[str]) -> _Result:
        if len(args) < 2 or not re.fullmatch(r"-?[ctxzvf]+", args[0]):
            raise _ShellError("tar: usage: tar -cf|-czf|-tf|-xf ARCHIVE [PATH...]", 2)
        letters = args[0].lstrip("-")
        modes = [m for m in "ctx" if m in letters]
        if len(modes) != 1 or not letters.endswith("f"):
            raise _ShellError("tar: You must specify exactly one of '-ctx' and end the options with 'f'", 2)
        archive, members = args[1], args[2:]
        if modes[0] == "c":
            return self._tar_create(archive, members, gzipped="z" in letters)
        try:
            raw = self._read_file(self._resolve(archive))
        except _FsError as error:
            return _Result(err=f"tar: {archive}: Cannot open: {error}\n", status=2)
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as archive_file:
                if modes[0] == "t":
                    return _Result(out="".join(m.name + ("/" if m.isdir() else "") + "\n" for m in archive_file))
                return self._tar_extract(archive_file)
        except (tarfile.TarError, OSError, EOFError, zlib.error):
            return _Result(err="tar: This does not look like a tar archive\n", status=2)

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
