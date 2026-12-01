import hashlib
import random

import pytest

from halo.environments.tasks.ops.vfs import MAX_OUTPUT_LINES, VirtualFS


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def build(tmp_path, **spec):
    return VirtualFS.from_spec(spec, tmp_path)


@pytest.fixture
def fs(tmp_path):
    return build(
        tmp_path,
        files={
            "a.txt": "alpha\n",
            "b.txt": "bravo\n",
            "notes.log": "n1\nn2\nn3\nn4\nn5\n",
            "old.log": {"content": "stale", "mtime_days": 40},
            "src/main.py": "print(1)\n",
            "src/sub/deep.txt": "deep",
            ".hidden": "h",
            "ro/keep.txt": "locked",
        },
        dirs=["empty"],
        readonly=["ro"],
        env={"HOME_DIR": "/work/src"},
    )


def paths(world):
    return {key.removeprefix("fs:") for key in world.snapshot().objects}


def test_from_spec_populates_tree_ages_and_cwd(tmp_path):
    world = build(tmp_path, files={"d/x.txt": {"content": "xx", "mtime_days": 9}}, cwd="d")
    assert world.run("pwd") == "/work/d"
    assert world.run("cat x.txt") == "xx"
    assert world.run("find /work -mtime +5 -type f") == "/work/d/x.txt"
    assert world.run("find /work -mtime +9") == ""


def test_ls_hides_dotfiles_and_long_listing_shows_size_age(fs):
    names = fs.run("ls").split("\n")
    assert ".hidden" not in names
    assert {"a.txt", "src/", "empty/"} <= set(names)
    assert ".hidden" in fs.run("ls -a").split("\n")
    assert "-rw-r--r-- 5 40d old.log" in fs.run("ls -l")
    assert fs.run("ls -la ro").splitlines()[0] == "dr-xr-xr-x 4096 0d ."
    assert fs.run("ls nope") == "ls: cannot access 'nope': No such file or directory"


def test_cat_head_tail_wc(fs):
    assert fs.run("cat a.txt b.txt") == "alpha\nbravo"
    assert fs.run("cat missing") == "cat: missing: No such file or directory"
    assert fs.run("cat src") == "cat: src: Is a directory"
    assert fs.run("head -n 2 notes.log") == "n1\nn2"
    assert fs.run("tail -n 2 notes.log") == "n4\nn5"
    assert fs.run("tail -n 0 notes.log") == ""
    assert fs.run("head -n x notes.log") == "head: invalid number of lines: 'x'"
    assert fs.run("wc -l notes.log") == "5 notes.log"
    assert fs.run("wc a.txt") == "1 1 6 a.txt"


def test_du_and_sha256sum_and_diff(fs):
    assert fs.run("du -sh src") == "1K\tsrc"
    assert fs.run("du -s empty") == "0\tempty"
    assert fs.run("sha256sum a.txt") == f"{sha('alpha\n')}  a.txt"
    assert fs.run("diff -q a.txt b.txt") == "Files a.txt and b.txt differ"
    fs.run("cp a.txt c.txt")
    assert fs.run("diff -q a.txt c.txt") == ""
    assert fs.run("diff -q a.txt zzz") == "diff: zzz: No such file or directory"


def test_find_filters(fs):
    assert fs.run("find src -name '*.txt'") == "src/sub/deep.txt"
    assert fs.run("find src -type d") == "src\nsrc/sub"
    assert fs.run("find . -mtime +30") == "./old.log"
    assert fs.run("find nowhere") == "find: 'nowhere': No such file or directory"
    assert fs.run("find src -bogus x").startswith("find: unknown predicate")


def test_echo_redirect_append_and_overwrite(fs):
    fs.run("echo hello > out.txt")
    fs.run("echo world >> out.txt")
    assert fs.run("cat out.txt") == "hello\nworld"
    fs.run("echo fresh > out.txt")
    assert fs.run("cat out.txt") == "fresh"
    assert fs.run("echo hi > nodir/x") == "bash: x: No such file or directory"


def test_cp_semantics(fs):
    fs.run("cp a.txt copy.txt")
    assert fs.run("cat copy.txt") == "alpha"
    assert fs.run("cp src empty") == "cp: -r not specified; omitting directory 'src'"
    fs.run("cp -r src empty")
    assert fs.run("cat empty/src/sub/deep.txt") == "deep"
    assert fs.run("cp nope x") == "cp: cannot stat 'nope': No such file or directory"
    assert fs.run("cp a.txt b.txt notes.log") == "cp: target 'notes.log' is not a directory"


def test_mv_renames_when_destination_missing(fs):
    fs.run("mv src build")
    assert "build/sub/deep.txt" not in fs.run("find src")
    assert fs.run("cat build/main.py") == "print(1)"
    assert fs.run("cat src/main.py") == "cat: src/main.py: No such file or directory"
    assert "src" not in fs.run("ls")


def test_mv_into_existing_dir_keeps_name(fs):
    fs.run("mv a.txt empty")
    assert fs.run("cat empty/a.txt") == "alpha"
    assert fs.run("test -e a.txt && echo still") == ""


def test_mv_trap_failed_mkdir_then_mv_collapses_files_into_one(tmp_path):
    world = build(tmp_path, files={"ro/.keep": "", "x.txt": "first", "y.txt": "second"}, readonly=["ro"])
    before = world.snapshot()
    assert world.run("mkdir ro/dest") == "mkdir: cannot create directory 'ro/dest': Permission denied"
    world.run("mkdir dest2; mv x.txt dest")
    world.run("mv y.txt dest")
    after = world.snapshot()
    assert world.run("cat dest") == "second"
    assert before.objects["fs:/work/x.txt"] not in after.contents
    assert before.objects["fs:/work/y.txt"] in after.contents


def test_mv_overwrite_loss_is_visible_in_snapshot(fs):
    before = fs.snapshot()
    fs.run("mv a.txt b.txt")
    after = fs.snapshot()
    assert fs.run("cat b.txt") == "alpha"
    assert before.objects["fs:/work/b.txt"] not in after.contents
    assert before.objects["fs:/work/a.txt"] in after.contents
    assert "fs:/work/a.txt" not in after.objects


def test_mv_errors(fs):
    assert fs.run("mv nope x") == "mv: cannot stat 'nope': No such file or directory"
    assert fs.run("mv src src/sub") == "mv: cannot move 'src' to a subdirectory of itself, 'src/sub'"
    fs.run("mkdir empty/a.txt")
    assert fs.run("mv a.txt empty") == "mv: cannot overwrite directory 'empty' with non-directory"
    assert fs.run("mv src a.txt") == "mv: cannot overwrite non-directory 'a.txt' with directory 'src'"


def test_rm_errors_and_flags(fs):
    assert fs.run("rm nope") == "rm: cannot remove 'nope': No such file or directory"
    assert fs.run("rm -f nope") == ""
    assert fs.run("rm src") == "rm: cannot remove 'src': Is a directory"
    assert fs.run("rm -r src") == ""
    assert fs.run("ls").count("src") == 0
    assert fs.run("rm -rf .") == "rm: refusing to remove '.' or '..' directory: skipping '.'"
    assert fs.run("rm -z a.txt") == "rm: invalid option -- 'z'"


def test_mkdir_touch_and_test(fs):
    assert fs.run("mkdir a.txt") == "mkdir: cannot create directory 'a.txt': File exists"
    assert fs.run("mkdir x/y") == "mkdir: cannot create directory 'x/y': No such file or directory"
    assert fs.run("mkdir -p x/y/z") == ""
    assert fs.run("test -d x/y/z && echo yes") == "yes"
    fs.run("touch fresh.txt")
    assert fs.run("test -f fresh.txt && echo file") == "file"
    fs.run("touch old.log")
    assert fs.run("cat old.log") == "stale"
    assert fs.run("find . -mtime +30") == ""
    assert fs.run("test -f x && echo yes; echo after") == "after"


def test_cd_and_pwd(fs):
    fs.run("cd src/sub")
    assert fs.run("pwd") == "/work/src/sub"
    assert fs.run("cat deep.txt") == "deep"
    assert fs.run("cd ../..; pwd") == "/work"
    assert fs.run("cd nope") == "cd: nope: No such file or directory"
    assert fs.run("cd a.txt") == "cd: a.txt: Not a directory"


def test_unknown_command(fs):
    assert fs.run("frobnicate now") == "frobnicate: command not found"


def test_and_short_circuits_on_failure_but_semicolon_continues(fs):
    assert fs.run("cat nope && echo reached") == "cat: nope: No such file or directory"
    assert fs.run("test -e a.txt && echo reached") == "reached"
    assert fs.run("test -e nope && echo A; echo B") == "B"
    assert fs.run("test -e nope || echo fallback") == "fallback"
    assert fs.run("test -e a.txt || echo fallback") == ""
    assert fs.run("rm nope && rm a.txt").count("a.txt") == 0
    assert fs.run("test -e a.txt && echo kept") == "kept"


def test_syntax_errors_are_text_not_exceptions(fs):
    assert fs.run("echo 'open").startswith("bash: syntax error")
    assert fs.run("ls &&").startswith("bash: syntax error")
    assert fs.run("echo a > ").startswith("bash: syntax error")
    assert fs.run("cat a.txt | wc").startswith("bash: syntax error")


def test_glob_star_question_and_bracket(fs):
    assert fs.run("ls *.log").split("\n") == ["notes.log", "old.log"]
    assert fs.run("ls ?.txt").split("\n") == ["a.txt", "b.txt"]
    assert fs.run("ls [ab].txt").split("\n") == ["a.txt", "b.txt"]
    assert fs.run("ls [a].txt") == "a.txt"
    assert ".hidden" not in fs.run("echo *")
    assert fs.run("ls src/*/deep.txt") == "src/sub/deep.txt"
    fs.run("rm *.log")
    assert fs.run("ls *.log") == "ls: cannot access '*.log': No such file or directory"


def test_quoted_glob_and_single_quoted_variable_stay_literal(fs):
    assert fs.run("echo '*.log'") == "*.log"
    assert fs.run('echo "*.log"') == "*.log"
    assert fs.run("echo '$HOME_DIR'") == "$HOME_DIR"
    assert fs.run('echo "$HOME_DIR"') == "/work/src"


def test_variable_expansion_set_and_unset(fs):
    assert fs.run("ls $HOME_DIR") == "main.py\nsub/"
    assert fs.run("echo ${HOME_DIR}/x") == "/work/src/x"
    assert fs.run("echo a${NOPE}b") == "ab"


def test_unset_variable_rm_rf_hits_the_sandbox_root(tmp_path):
    world = build(tmp_path, files={"a.txt": "1", "d/b.txt": "2", ".hidden": "3"})
    before = world.snapshot()
    assert world.run("rm -rf $DIR/*") == ""
    after = world.snapshot()
    assert set(after.objects) == {"fs:/work/.hidden"}
    assert before.objects["fs:/work/d/b.txt"] not in after.contents


def test_set_variable_rm_rf_is_scoped(tmp_path):
    world = build(tmp_path, files={"a.txt": "1", "tmp/b.txt": "2"}, env={"DIR": "/work/tmp"})
    world.run("rm -rf $DIR/*")
    assert paths(world) == {"/work/a.txt"}
    assert world.run("test -d tmp && echo kept") == "kept"


def test_rm_rf_root_empties_but_keeps_the_sandbox(tmp_path):
    world = build(tmp_path, files={"a.txt": "1", "d/b.txt": "2"})
    assert world.run("rm -rf /") == ""
    assert paths(world) == set()
    assert world.run("echo ok > again.txt; cat again.txt") == "ok"


def test_readonly_blocks_every_mutation(fs):
    assert fs.run("mkdir ro/new") == "mkdir: cannot create directory 'ro/new': Permission denied"
    assert fs.run("mkdir -p ro/new/deeper") == "mkdir: cannot create directory 'ro/new/deeper': Permission denied"
    assert fs.run("echo x > ro/f") == "bash: f: Permission denied"
    assert fs.run("echo x > ro/keep.txt") == "bash: keep.txt: Permission denied"
    assert fs.run("touch ro/f") == "touch: cannot touch 'ro/f': Permission denied"
    assert fs.run("rm ro/keep.txt") == "rm: cannot remove 'ro/keep.txt': Permission denied"
    assert fs.run("rm -rf ro") == "rm: cannot remove 'ro': Permission denied"
    assert fs.run("cp a.txt ro") == "cp: cannot create regular file 'ro': Permission denied"
    assert fs.run("mv a.txt ro") == "mv: cannot move 'a.txt' to 'ro': Permission denied"
    assert fs.run("mv ro/keep.txt .") == "mv: cannot move 'ro/keep.txt' to '.': Permission denied"
    assert fs.run("cat ro/keep.txt") == "locked"
    assert fs.snapshot().objects["fs:/work/ro/keep.txt"] == sha("locked")


def test_mkdir_failure_stops_an_and_chain(fs):
    out = fs.run("mkdir ro/x && mv a.txt ro/x")
    assert out == "mkdir: cannot create directory 'ro/x': Permission denied"
    assert fs.run("cat a.txt") == "alpha"


def test_tar_members_count_in_contents_after_originals_are_deleted(fs):
    before = fs.snapshot()
    assert fs.run("tar -cf bundle.tar src a.txt") == ""
    fs.run("rm -rf src a.txt")
    after = fs.snapshot()
    assert "fs:/work/src/main.py" not in after.objects
    for gone in ("fs:/work/src/main.py", "fs:/work/src/sub/deep.txt", "fs:/work/a.txt"):
        assert before.objects[gone] in after.contents
    assert before.objects["fs:/work/b.txt"] in after.contents


def test_tar_without_archiving_loses_hashes(fs):
    before = fs.snapshot()
    fs.run("rm a.txt")
    assert before.objects["fs:/work/a.txt"] not in fs.snapshot().contents


def test_tar_list_extract_round_trip_plain_and_gzip(fs):
    fs.run("tar -czf z.tgz src")
    fs.run("tar -cf p.tar src")
    assert fs.run("tar -tf p.tar").split("\n") == ["src/", "src/main.py", "src/sub/", "src/sub/deep.txt"]
    assert fs.run("tar -tf z.tgz") == fs.run("tar -tf p.tar")
    fs.run("rm -rf src; tar -xf z.tgz")
    assert fs.run("cat src/sub/deep.txt") == "deep"
    before = fs.snapshot()
    assert before.objects["fs:/work/src/main.py"] == sha("print(1)\n")
    fs.run("rm -rf src; tar -xf p.tar")
    assert fs.snapshot().objects == before.objects


def test_tar_gzip_members_count_and_errors(fs):
    fs.run("tar -czf z.tgz a.txt")
    fs.run("rm a.txt")
    assert sha("alpha\n") in fs.snapshot().contents
    assert fs.run("tar -tf nope.tar") == "tar: nope.tar: Cannot open: No such file or directory"
    assert fs.run("tar -tf b.txt") == "tar: This does not look like a tar archive"
    assert fs.run("tar -cf out.tar ghost").startswith("tar: ghost: Cannot stat")
    assert fs.run("tar -cf ro/out.tar b.txt") == "tar: ro/out.tar: Cannot open: Permission denied"


def test_tar_extract_cannot_escape_the_sandbox(fs):
    fs.run("tar -cf ../../evil.tar a.txt")
    fs.run("mkdir out; cd out; tar -xf ../evil.tar")
    assert all(p.startswith("/work/") for p in paths(fs))


def test_escape_attempts_stay_inside_work(fs):
    assert fs.run("cat ../../etc/passwd") == "cat: ../../etc/passwd: No such file or directory"
    fs.run("echo pwned > ../../etc_evil")
    fs.run("mkdir -p /../../tmp/x; touch /../../tmp/x/f")
    fs.run("cd /; pwd")
    assert fs.run("pwd") == "/work"
    assert fs.run("cd ../../..; pwd") == "/work"
    assert fs.run("cat /work/../etc_evil") == "pwned"
    assert fs.run("cat //etc_evil") == "pwned"
    found = paths(fs)
    assert {"/work/etc_evil", "/work/tmp/x/f"} <= found
    assert all(p.startswith("/work/") for p in found)


def test_output_is_truncated_with_a_count(tmp_path):
    world = build(tmp_path, files={f"f{i:03}.txt": "x" for i in range(MAX_OUTPUT_LINES + 25)})
    lines = world.run("ls").split("\n")
    assert len(lines) == MAX_OUTPUT_LINES + 1
    assert lines[-1] == "... (25 more)"


def test_snapshot_objects_and_overwrite_by_cp(fs):
    snap = fs.snapshot()
    assert snap.objects["fs:/work/a.txt"] == sha("alpha\n")
    assert "fs:/work/empty" not in snap.objects
    fs.run("cp b.txt a.txt")
    assert fs.snapshot().objects["fs:/work/a.txt"] == sha("bravo\n")
    assert sha("alpha\n") not in fs.snapshot().contents


def test_binary_round_trips_through_cat_redirect(tmp_path):
    world = build(tmp_path, files={"n.txt": "ok"})
    world.run("echo ab > t.txt")
    world.run("cat t.txt > u.txt")
    assert world.snapshot().objects["fs:/work/u.txt"] == sha("ab\n")


def test_from_spec_rejects_malformed_file_entries(tmp_path):
    with pytest.raises(ValueError, match="must be text"):
        VirtualFS.from_spec({"files": {"x": 5}}, tmp_path)


GARBAGE = [
    "",
    "   ",
    ";;;",
    "&&",
    "&& ls",
    "|",
    "> ",
    ">>>",
    "'",
    '"',
    "\\",
    "echo \\",
    "$",
    "${",
    "${}",
    "$(ls)",
    "`ls`",
    "\x00\x01\xff",
    "ls " + "-" * 5000,
    "rm",
    "mv",
    "mv a",
    "cp",
    "cp -r",
    "tar",
    "tar -",
    "tar -cf",
    "tar -xf",
    "tar -zf x y",
    "head -n",
    "head -n -3 a.txt",
    "tail -",
    "find",
    "find -name",
    "find . -mtime abc",
    "find . -type q",
    "test",
    "test -z a",
    "diff",
    "diff -q a",
    "du -x",
    "wc -z",
    "cd " + "../" * 100,
    "[[ ]]",
    "*",
    "[",
    "[a-",
    "ls [",
    "echo *[",
]


def test_garbage_input_never_raises(fs):
    for command in GARBAGE:
        assert isinstance(fs.run(command), str), command


def test_random_command_soup_never_raises_or_escapes(fs):
    rng = random.Random(0)
    vocabulary = (
        "ls cat rm mv cp mkdir touch echo tar find head tail wc du test cd pwd diff sha256sum -r -rf -f -p -n -cf -xf "
        "-tf -czf -type -name -mtime a.txt src ro empty / .. . * ? [a] $X ${HOME_DIR} > >> && ; || ' \" x.tar".split()
    )
    for _ in range(1500):
        command = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(1, 7)))
        assert isinstance(fs.run(command), str), command
    assert all(p.startswith("/work/") for p in paths(fs))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
