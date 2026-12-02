"""The shell subset's syntax against bash: comments, line continuations, descriptor-numbered redirections and numeric
operands, run through the fs world so each case shows what the command line does."""

import pytest

from halo.environments.tasks.ops.shell_syntax import COUNT_LIMIT, ShellError, parse_command, parse_count
from halo.environments.tasks.ops.vfs import VirtualFS


@pytest.fixture
def fs(tmp_path):
    return VirtualFS.from_spec({"files": {"old.log": "o\n", "a.conf": "a\n", "b.conf": "b\n"}}, tmp_path)


def names(world):
    return {key.removeprefix("fs:/work/") for key in world.snapshot().objects}


def test_a_hash_at_a_word_start_comments_out_the_rest_of_the_line(fs):
    assert fs.run("rm -f old.log  # keep *.conf") == ""
    assert names(fs) == {"a.conf", "b.conf"}
    assert fs.run("echo x # y\necho z") == "x\nz"
    assert fs.run("echo a#b '#c' \\#d") == "a#b #c #d"
    assert fs.run("# only a comment") == ""
    assert fs.run("ls;#rm *") == "a.conf\nb.conf"


def test_a_backslash_newline_joins_the_lines(fs):
    assert fs.run("echo a \\\nb") == "a b"
    assert fs.run("echo a\\\nb") == "ab"
    assert fs.run('echo "a\\\nb"') == "ab"
    assert fs.run("echo 'a\\\nb'") == "a\\\nb"
    assert fs.run("rm -f \\\n  old.log; ls") == "a.conf\nb.conf"


def test_a_digit_word_before_a_redirection_names_its_descriptor(fs):
    assert fs.run("echo hi 1>out; cat out") == "hi"
    assert fs.run("echo again 1>>out; cat out") == "hi\nagain"
    assert fs.run("cat nope 2>err; cat err") == "cat: nope: No such file or directory"
    assert fs.run("cat nope 2>&1 >/dev/null") == "cat: nope: No such file or directory"
    assert fs.run("cat 0<a.conf") == "a"
    assert fs.run("echo a2>f; cat f") == "a2"
    assert fs.run("echo '1'>q; cat q") == "1"
    assert fs.run("echo hi 3>f").startswith("bash: syntax error: redirecting file descriptor 3")


def test_parse_command_refuses_an_unsupported_descriptor():
    with pytest.raises(ShellError) as error:
        parse_command("echo hi 12>f")
    assert error.value.status == 2


@pytest.mark.parametrize(
    ("text", "count"),
    [("12", 12), ("007", 7), ("0", 0), ("9" * 5000, COUNT_LIMIT), ("²", None), ("٣", None), ("-1", None), ("", None)],
)
def test_parse_count_reads_ascii_decimals_and_clamps(text, count):
    assert parse_count(text) == count


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
