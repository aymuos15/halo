"""The POSIX shell subset the Undo-able fs world accepts, as syntax: tokens, words with their quoting, redirections,
simple commands, ``for`` loops, pipelines and ``&&``/``||``/``;`` lists. :func:`parse_command` turns a command line
into that tree or raises :class:`ShellError`, the error every simulated command reports with the message it would print;
:func:`parse_count` reads a numeric operand."""

import re
from dataclasses import dataclass

# Deepest nesting of for-loops (and of find's ``!``/parentheses, and of find -exec/xargs runs) a command may use.
MAX_NESTING = 32
# A numeric operand saturates here, as coreutils clamps an oversized count.
COUNT_LIMIT = 10**18
# ``2>&1`` is one token: the only use of ``&`` the subset accepts.
_FD_OPERATORS = ("2>&1", "2>>", "2>")
_TOKEN_OPERATORS = ("&&", "||", ">>", ">", ";", "|", "<")
_UNSUPPORTED_CHARS = "&()`"
_CHAIN_OPERATORS = frozenset({"&&", "||", ";"})
_REDIRECT_OPERATORS = frozenset({">", ">>", "<", "2>", "2>>", "2>&1"})
# Reserved words of compound commands outside the subset: refused at command position, words anywhere else.
_UNSUPPORTED_KEYWORDS = frozenset({"while", "until", "if", "then", "elif", "else", "fi", "case", "esac", "{", "}"})
_NAME = re.compile(r"[A-Za-z_]\w*")


class ShellError(Exception):
    """A whole command failed with a complete message line and an exit status (2 marks a usage error)."""

    def __init__(self, message: str, status: int = 1):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Operator:
    text: str


@dataclass(frozen=True)
class Word:
    """A shell word as ``(text, quote)`` segments; ``quote`` is ``'``, ``"`` or empty (unquoted)."""

    segments: tuple[tuple[str, str], ...]

    @property
    def keyword(self) -> str | None:
        """The word's text when it is one unquoted segment, the only form a reserved word or assignment takes."""
        if len(self.segments) == 1 and not self.segments[0][1]:
            return self.segments[0][0]
        return None


@dataclass(frozen=True)
class Redirect:
    """``operator`` in ``>``, ``>>``, ``<``, ``2>``, ``2>>``, ``2>&1``; ``target`` is ``None`` only for ``2>&1``."""

    operator: str
    target: Word | None


@dataclass(frozen=True)
class SimpleCommand:
    words: tuple[Word, ...]
    redirects: tuple[Redirect, ...]


@dataclass(frozen=True)
class ForLoop:
    """``for variable in items; do body; done`` with the redirections that follow ``done``."""

    variable: str
    items: tuple[Word, ...]
    body: "CommandList"
    redirects: tuple[Redirect, ...]


Pipeline = tuple[SimpleCommand | ForLoop, ...]
# Each pipeline with the operator that joins it to the previous one (``;`` for the first).
CommandList = tuple[tuple[str, Pipeline], ...]


def parse_count(text: str) -> int | None:
    """``text`` as a non-negative decimal count clamped to ``COUNT_LIMIT``; ``None`` unless it is ASCII digits."""
    if not re.fullmatch(r"[0-9]+", text):
        return None
    digits = text.lstrip("0") or "0"
    return min(int(digits), COUNT_LIMIT) if len(digits) <= len(str(COUNT_LIMIT)) else COUNT_LIMIT


def _io_number_redirect(fd: str, rest: str) -> tuple[str, int]:
    """The redirection a digits-only word ``fd`` makes with the operator ``rest`` starts with (``1>`` is ``>``), and
    how many characters of ``rest`` it takes; raises :class:`ShellError` for a descriptor outside the subset."""
    if fd == "1":
        for operator in (">>", ">"):
            if rest.startswith(operator):
                return operator, len(operator)
    if fd == "2":
        for operator in (">&1", ">>", ">"):
            if rest.startswith(operator):
                return "2" + operator, len(operator)
    if fd == "0" and rest.startswith("<"):
        return "<", 1
    raise ShellError(f"bash: syntax error: redirecting file descriptor {fd} this way is not supported", 2)


def tokenize(command: str) -> list[Operator | Word]:
    """Split ``command`` into words and operators: a newline outside quotes is ``;``, a backslash-newline joins lines
    and an unquoted ``#`` that starts a word comments out the rest of its line."""
    tokens: list[Operator | Word] = []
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
            tokens.append(Word(tuple(segments)))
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
            elif quote == '"' and c == "\\" and command[i + 1 : i + 2] == "\n":
                i += 1
            elif quote == '"' and c == "\\" and command[i + 1 : i + 2] in ('"', "\\", "$"):
                text.append(command[i + 1])
                i += 1
            else:
                text.append(c)
        elif c in "'\"":
            flush_text()
            quote = c
            in_word = True
        elif c == "\\" and command[i + 1 : i + 2] == "\n":
            i += 1
        elif c == "#" and not in_word:
            newline = command.find("\n", i)
            i = len(command) if newline < 0 else newline
            continue
        elif c == "\\" and i + 1 < len(command):
            flush_text()
            segments.append((command[i + 1], "'"))
            in_word = True
            i += 1
        elif c == "\n":
            end_word()
            tokens.append(Operator(";"))
        elif c.isspace():
            end_word()
        elif c in "<>" and in_word and not segments and re.fullmatch(r"[0-9]+", "".join(text)):
            operator, length = _io_number_redirect("".join(text), command[i:])
            text.clear()
            in_word = False
            tokens.append(Operator(operator))
            i += length - 1
        else:
            fd_operator = None if in_word else next((op for op in _FD_OPERATORS if command.startswith(op, i)), None)
            operator = fd_operator or next((op for op in _TOKEN_OPERATORS if command.startswith(op, i)), None)
            if operator:
                end_word()
                tokens.append(Operator(operator))
                i += len(operator) - 1
            elif c in _UNSUPPORTED_CHARS:
                raise ShellError(f"bash: syntax error: '{c}' is not supported", 2)
            else:
                text.append(c)
                in_word = True
        i += 1
    if quote:
        raise ShellError("bash: syntax error: unterminated quote", 2)
    end_word()
    return tokens


def _unexpected(token: Operator | Word | None) -> ShellError:
    if token is None:
        return ShellError("bash: syntax error: unexpected end of input", 2)
    text = token.text if isinstance(token, Operator) else "".join(t for t, _ in token.segments)
    return ShellError(f"bash: syntax error near unexpected token '{text}'", 2)


class _Parser:
    """Recursive descent over the tokens: list := pipeline ((&& | || | ;) pipeline)*, pipeline := command (| command)*,
    command := for-loop | simple command."""

    def __init__(self, tokens: list[Operator | Word]):
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def parse(self) -> CommandList:
        commands = self._list(terminator=None)
        if self._pos < len(self._tokens):
            raise _unexpected(self._peek())
        return commands

    def _peek(self) -> Operator | Word | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _at_keyword(self, keyword: str | None) -> bool:
        token = self._peek()
        return keyword is not None and isinstance(token, Word) and token.keyword == keyword

    def _list(self, terminator: str | None) -> CommandList:
        entries: list[tuple[str, Pipeline]] = []
        connector = ";"
        while True:
            token = self._peek()
            if token is None or self._at_keyword(terminator):
                if connector != ";":
                    raise _unexpected(token)
                return tuple(entries)
            if isinstance(token, Operator):
                if token.text != ";" or connector != ";":
                    raise _unexpected(token)
                self._pos += 1
                continue
            entries.append((connector, self._pipeline()))
            token = self._peek()
            connector = ";"
            if isinstance(token, Word) and not self._at_keyword(terminator):
                raise _unexpected(token)
            if isinstance(token, Operator) and token.text in _CHAIN_OPERATORS:
                connector = token.text
                self._pos += 1

    def _pipeline(self) -> Pipeline:
        commands = [self._command()]
        while isinstance(self._peek(), Operator) and self._peek().text == "|":
            self._pos += 1
            token = self._peek()
            if not isinstance(token, Word):
                raise _unexpected(token)
            commands.append(self._command())
        return tuple(commands)

    def _command(self) -> SimpleCommand | ForLoop:
        token = self._peek()
        keyword = token.keyword if isinstance(token, Word) else None
        if keyword == "for":
            return self._for_loop()
        if keyword in ("do", "done", "in"):
            raise _unexpected(token)
        if keyword in _UNSUPPORTED_KEYWORDS:
            raise ShellError(f"bash: syntax error: '{keyword}' is not supported", 2)
        words: list[Word] = []
        redirects = self._redirects(words)
        return SimpleCommand(tuple(words), redirects)

    def _redirects(self, words: list[Word] | None) -> tuple[Redirect, ...]:
        """Redirections, and with ``words`` the command's words too, up to the next non-redirect operator."""
        redirects: list[Redirect] = []
        while True:
            token = self._peek()
            if isinstance(token, Word) and words is not None:
                words.append(token)
            elif isinstance(token, Operator) and token.text in _REDIRECT_OPERATORS:
                if token.text == "2>&1":
                    redirects.append(Redirect(token.text, None))
                else:
                    self._pos += 1
                    target = self._peek()
                    if not isinstance(target, Word):
                        raise (
                            _unexpected(target)
                            if target
                            else ShellError("bash: syntax error near unexpected token 'newline'", 2)
                        )
                    redirects.append(Redirect(token.text, target))
            else:
                return tuple(redirects)
            self._pos += 1

    def _expect_keyword(self, keyword: str) -> None:
        if not self._at_keyword(keyword):
            raise _unexpected(self._peek())
        self._pos += 1

    def _for_loop(self) -> ForLoop:
        self._pos += 1
        name = self._peek()
        if not isinstance(name, Word) or name.keyword is None or not _NAME.fullmatch(name.keyword):
            if isinstance(name, Word):
                raise ShellError(f"bash: '{''.join(t for t, _ in name.segments)}': not a valid identifier", 1)
            raise _unexpected(name)
        self._pos += 1
        items: list[Word] = []
        if self._at_keyword("in"):
            self._pos += 1
            while isinstance(self._peek(), Word):
                items.append(self._peek())
                self._pos += 1
        while isinstance(self._peek(), Operator) and self._peek().text == ";":
            self._pos += 1
        self._expect_keyword("do")
        self._depth += 1
        if self._depth > MAX_NESTING:
            raise ShellError("bash: syntax error: for-loops nested too deeply", 2)
        body = self._list(terminator="done")
        if not body:
            raise _unexpected(self._peek())
        self._expect_keyword("done")
        self._depth -= 1
        return ForLoop(name.keyword, tuple(items), body, self._redirects(None))


def parse_command(command: str) -> CommandList:
    """Parse one command line; raises :class:`ShellError` (status 2) on a syntax error or an unsupported construct."""
    return _Parser(tokenize(command)).parse()
