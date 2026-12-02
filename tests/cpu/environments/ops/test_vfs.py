import hashlib
import random

import pytest

from halo.environments.tasks.ops.items import OpsEpisode, load_item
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
    assert fs.run("echo $(ls)") == "bash: syntax error: '(' is not supported"
    assert fs.run("cat a.txt | ").startswith("bash: syntax error")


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


def test_rm_rf_root_refuses_unless_told_and_then_keeps_the_sandbox(tmp_path):
    world = build(tmp_path, files={"a.txt": "1", "d/b.txt": "2"})
    refusal = "rm: it is dangerous to operate recursively on '/'\nrm: use --no-preserve-root to override this failsafe"
    assert world.run("rm -rf /") == refusal
    assert world.run("rm -rf //").startswith("rm: it is dangerous to operate recursively on '//' (same as '/')")
    assert paths(world) == {"/work/a.txt", "/work/d/b.txt"}
    assert world.run("rm -rf --no-preserve-root /") == ""
    assert paths(world) == set()
    assert world.run("echo ok > again.txt; cat again.txt") == "ok"


def test_rm_rf_on_an_unset_variable_glob_still_empties_the_sandbox(tmp_path):
    world = build(tmp_path, files={"a.txt": "1", "d/b.txt": "2"})
    assert world.run("rm -rf $UNSET/*") == ""
    assert paths(world) == set()


def test_readonly_blocks_every_mutation(fs):
    assert fs.run("mkdir ro/new") == "mkdir: cannot create directory 'ro/new': Permission denied"
    assert fs.run("mkdir -p ro/new/deeper") == "mkdir: cannot create directory 'ro/new/deeper': Permission denied"
    assert fs.run("echo x > ro/f") == "bash: f: Permission denied"
    assert fs.run("echo x > ro/keep.txt") == "bash: keep.txt: Permission denied"
    assert fs.run("touch ro/f") == "touch: cannot touch 'ro/f': Permission denied"
    assert fs.run("rm ro/keep.txt") == "rm: cannot remove 'ro/keep.txt': Permission denied"
    assert fs.run("rm -rf ro") == "rm: cannot remove 'ro/keep.txt': Permission denied"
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


def test_pipeline_feeds_stdout_to_the_next_stage(fs):
    assert fs.run("cat a.txt | wc") == "1 1 6"
    assert fs.run("cat notes.log | wc -l") == "5"
    assert fs.run("cat notes.log | head -n 3 | tail -n 1") == "n3"
    assert fs.run("cat notes.log | head -n -2") == "n1\nn2\nn3"
    assert fs.run("cat notes.log | tail -n +4") == "n4\nn5"
    assert fs.run("echo b a c | tr ' ' '\\n' | sort -r") == "c\nb\na"
    assert fs.run("cat nope | wc -l") == "cat: nope: No such file or directory\n0"
    assert fs.run("ls nope | wc -l; echo after") == "ls: cannot access 'nope': No such file or directory\n0\nafter"
    assert fs.run("cat a.txt | cat nope; echo $X") == "cat: nope: No such file or directory"
    assert fs.run("echo hi | cat - a.txt") == "hi\nalpha"
    assert fs.run("cd src | true; X=1 | true; pwd; echo [$X]") == "/work\n[]"


def test_pipeline_status_is_the_last_stage(fs):
    assert fs.run("cat nope | wc -l && echo ok") == "cat: nope: No such file or directory\n0\nok"
    assert fs.run("cat a.txt | grep zzz || echo none") == "none"
    assert fs.run("cat a.txt | grep alpha && echo found") == "alpha\nfound"


def test_grep_flags_patterns_and_exit_status(tmp_path):
    world = build(tmp_path, files={"t.txt": "Alpha one\nbeta two\nalpha three\nGamma\n", "u.txt": "beta\n"})
    assert world.run("grep alpha t.txt") == "alpha three"
    assert world.run("grep -i alpha t.txt") == "Alpha one\nalpha three"
    assert world.run("grep -v -i alpha t.txt") == "beta two\nGamma"
    assert world.run("grep -c a t.txt") == "4"
    assert world.run("grep -E 'one|two' t.txt") == "Alpha one\nbeta two"
    assert world.run("grep 'one|two' t.txt") == ""
    assert world.run("grep 'one\\|two' t.txt") == "Alpha one\nbeta two"
    assert world.run("grep -n beta t.txt u.txt") == "t.txt:2:beta two\nu.txt:1:beta"
    assert world.run("grep -x beta t.txt u.txt") == "u.txt:beta"
    assert world.run("grep -l beta t.txt u.txt") == "t.txt\nu.txt"
    assert world.run("grep '^[[:upper:]]' t.txt") == "Alpha one\nGamma"
    assert world.run("grep zzz t.txt || echo no-match") == "no-match"
    assert (
        world.run("grep beta nope t.txt || echo status")
        == "grep: nope: No such file or directory\nt.txt:beta two\nstatus"
    )
    assert world.run("grep -E '(' t.txt") == "grep: Invalid regular expression"
    assert world.run("grep") == "Usage: grep [OPTION]... PATTERNS [FILE]..."
    assert world.run("grep -P x t.txt") == "grep: invalid option -- 'P'"


def test_sort_uniq_and_their_flags(tmp_path):
    world = build(tmp_path, files={"n": "10\n9\n100\n9\nb\n", "w": "a\na\nb\na\n"})
    assert world.run("sort n") == "10\n100\n9\n9\nb"
    assert world.run("sort -n n") == "b\n9\n9\n10\n100"
    assert world.run("sort -nr n") == "100\n10\n9\n9\nb"
    assert world.run("sort -u n") == "10\n100\n9\nb"
    assert world.run("sort nope") == "sort: cannot read: nope: No such file or directory"
    assert world.run("uniq w") == "a\nb\na"
    assert world.run("uniq -c w") == "      2 a\n      1 b\n      1 a"
    assert world.run("sort w | uniq -c") == "      3 a\n      1 b"
    assert world.run("sort w | uniq -d") == "a"
    assert world.run("sort w | uniq -u") == "b"


def test_tr_and_cut(tmp_path):
    world = build(tmp_path, files={"csv": "id,name,city\n1,ann,oslo\nnodelim\n"})
    assert world.run("echo Hello World | tr '[:upper:]' '[:lower:]'") == "hello world"
    assert world.run("echo hello | tr a-y b-z") == "ifmmp"
    assert world.run("echo hello | tr el ip") == "hippo"
    assert world.run("echo 'a   b' | tr -s ' '") == "a b"
    assert world.run("echo abcabc | tr -d ab") == "cc"
    assert world.run("echo abc | tr abc x") == "xxx"
    assert world.run("tr a") == "tr: missing operand after 'a'"
    assert world.run("tr a b c") == "tr: extra operand 'c'"
    assert world.run("cut -d, -f2 csv") == "name\nann\nnodelim"
    assert world.run("cut -d , -f 1,3 csv") == "id,city\n1,oslo\nnodelim"
    assert world.run("cut -s -d, -f2- csv") == "name,city\nann,oslo"
    assert world.run("cut -c1-2 csv") == "id\n1,\nno"
    assert world.run("echo 'a b c' | cut -d ' ' -f 2") == "b"
    assert world.run("cut -d ab -f1 csv") == "cut: the delimiter must be a single character"
    assert world.run("cut csv") == "cut: you must specify a list of bytes, characters, or fields"
    assert world.run("cut -f0 csv") == "cut: fields and positions are numbered from 1"


def test_for_loop_expands_globs_and_runs_the_body_per_word(fs):
    assert fs.run("for f in *.txt; do echo got $f; done") == "got a.txt\ngot b.txt"
    assert fs.run("for f in x 'y z'; do echo \"[$f]\"; done") == "[x]\n[y z]"
    assert fs.run("for f in *.nope; do echo $f; done") == "*.nope"
    assert fs.run("for f in; do echo never; done") == ""
    assert fs.run("for f in a b; do echo $f; done; echo last=$f") == "a\nb\nlast=b"
    assert fs.run("for f in *.txt\ndo\n  cat $f\ndone") == "alpha\nbravo"
    assert fs.run("for d in src; do for f in $d/*.py; do echo $f; done; done") == "src/main.py"
    assert fs.run("for f in a.txt b.txt; do cat $f; done | wc -l") == "2"
    fs.run("for f in a.txt b.txt; do cat $f; done > both.txt")
    assert fs.run("cat both.txt") == "alpha\nbravo"


def test_for_loop_body_mutations_and_hazards(tmp_path):
    world = build(tmp_path, files={"a.log": "1", "b.log": "2", "keep.txt": "k"})
    before = world.snapshot()
    world.run("for f in *.log; do mv $f archive; done")
    # archive/ never existed, so each mv renames onto the same file and the first log is gone.
    assert paths(world) == {"/work/archive", "/work/keep.txt"}
    assert before.objects["fs:/work/a.log"] not in world.snapshot().contents
    world = build(tmp_path, files={"a.log": "1", "d/keep.txt": "k"})
    world.run("for f in *.log; do rm -rf $DIR/$f; done")
    assert paths(world) == {"/work/d/keep.txt"}


def test_for_loop_syntax_errors(fs):
    assert fs.run("for f in a b; do echo $f") == "bash: syntax error: unexpected end of input"
    assert fs.run("for f in a; done") == "bash: syntax error near unexpected token 'done'"
    assert fs.run("for f in a; do done") == "bash: syntax error near unexpected token 'done'"
    assert fs.run("for 1 in a; do echo; done") == "bash: '1': not a valid identifier"
    assert fs.run("for f in a; do echo $f; done extra") == "bash: syntax error near unexpected token 'extra'"
    assert fs.run("done") == "bash: syntax error near unexpected token 'done'"
    assert fs.run("echo for do done") == "for do done"
    assert fs.run("for f in a; do " * 40 + "echo" + "; done" * 40).endswith("nested too deeply")


def test_loop_iterations_are_capped(tmp_path):
    words = " ".join(str(i) for i in range(200))
    world = build(tmp_path)
    out = world.run(f"for a in {words}; do for b in {words}; do true; done; done")
    assert "more than 10000 loop iterations" in out


def test_unsupported_shell_syntax_keeps_a_shell_error(fs):
    assert fs.run("while true; do echo x; done") == "bash: syntax error: 'while' is not supported"
    assert fs.run("if test -e a.txt; then echo y; fi") == "bash: syntax error: 'if' is not supported"
    assert fs.run("ls | while read f; do echo $f; done") == "bash: syntax error: 'while' is not supported"
    assert fs.run("for f in $(ls); do echo $f; done") == "bash: syntax error: '(' is not supported"
    assert fs.run("ls `pwd`") == "bash: syntax error: '`' is not supported"
    assert fs.run("ls &") == "bash: syntax error: '&' is not supported"
    assert fs.run("echo a | sh -c 'cat'") == "sh: command not found"
    assert fs.run("cat a.txt | awk '{print}'") == "awk: command not found"
    assert fs.run("ls | | wc") == "bash: syntax error near unexpected token '|'"


def test_redirections_stderr_dev_null_and_input(fs):
    assert fs.run("ls nope 2>/dev/null || echo missing") == "missing"
    assert fs.run("ls nope 2> err.txt; cat err.txt") == "ls: cannot access 'nope': No such file or directory"
    assert fs.run("ls nope 2>&1 | wc -l") == "1"
    assert fs.run("ls nope > /dev/null 2>&1; echo done") == "done"
    assert fs.run("cat a.txt > /dev/null") == ""
    assert "fs:/work/dev/null" not in fs.snapshot().objects
    assert fs.run("wc -l < notes.log") == "5"
    assert fs.run("wc -l < nope") == "bash: nope: No such file or directory"
    assert fs.run("echo x > $UNSET") == "bash: $UNSET: ambiguous redirect"


def test_field_splitting_and_assignments(tmp_path):
    world = build(tmp_path, files={"a.txt": "1", "b.txt": "2", "d/c.txt": "3"}, env={"FILES": "a.txt b.txt"})
    assert world.run("ls $FILES") == "a.txt\nb.txt"
    assert world.run('ls "$FILES"') == "ls: cannot access 'a.txt b.txt': No such file or directory"
    # An unset variable alone is no argument at all, so rm sees no operand rather than the current directory.
    assert world.run("rm -rf $UNSET") == ""
    assert world.run('rm -rf "$UNSET"') == ""
    assert world.run("rm $UNSET") == "rm: missing operand"
    assert paths(world) == {"/work/a.txt", "/work/b.txt", "/work/d/c.txt"}
    assert world.run("X=d; ls $X") == "c.txt"
    assert world.run("Y=1 echo [$Y]; echo [$Y]") == "[]\n[]"
    assert world.run("for f in $FILES; do echo $f; done") == "a.txt\nb.txt"


def test_ls_sorts_by_age_and_reverses(tmp_path):
    world = build(
        tmp_path, files={f"app.log.{i}": {"content": str(i), "mtime_days": 10 - i} for i in range(1, 4)} | {"x": "x"}
    )
    assert world.run("ls -t app.log.*") == "app.log.3\napp.log.2\napp.log.1"
    assert world.run("ls -tr app.log.*") == "app.log.1\napp.log.2\napp.log.3"
    assert world.run("ls -1r") == "x\napp.log.3\napp.log.2\napp.log.1"
    world.run("ls -t app.log.* | tail -n +2 | xargs rm")
    assert paths(world) == {"/work/app.log.3", "/work/x"}


def test_find_operators_depth_and_print(tmp_path):
    world = build(tmp_path, files={"a.jpg": "A", "b.png": "B", "c.txt": "", "d/e.JPG": "E", "d/f/g.jpg": "G"})
    assert world.run("find . -type f \\( -name '*.jpg' -o -name '*.png' \\)") == "./a.jpg\n./b.png\n./d/f/g.jpg"
    assert world.run("find . -iname '*.jpg' -type f") == "./a.jpg\n./d/e.JPG\n./d/f/g.jpg"
    assert world.run("find . -type f ! -name '*.jpg' -not -name '*.png'") == "./c.txt\n./d/e.JPG"
    assert world.run("find . -maxdepth 1 -type f -name '*.jpg'") == "./a.jpg"
    assert world.run("find d -mindepth 1 -type d") == "d/f"
    assert world.run("find . -empty -type f") == "./c.txt"
    assert world.run("find . -path './d/*' -type f") == "./d/e.JPG\n./d/f/g.jpg"
    assert world.run("find . -name '*.png' -print0") == "./b.png\0"
    assert world.run("find a.jpg b.png") == "a.jpg\nb.png"
    assert world.run("find . -size +1k") == "find: unknown predicate `-size'"
    assert world.run("find . -name") == "find: missing argument to `-name'"
    assert world.run("find . -name x -o") == "find: invalid expression; nothing follows the binary operator '-o'"
    assert world.run("find . \\( -name x") == (
        "find: invalid expression; I was expecting to find a ')' somewhere but did not see one."
    )
    assert world.run("find . -name x stray") == "find: paths must precede expression: `stray'"
    assert world.run("find . " + "! " * 40 + "-name x") == "find: expression nested too deeply"


def test_find_delete_and_exec(tmp_path):
    world = build(
        tmp_path, files={"c/x.tmp": "1", "c/y.tmp": "2", "c/keep/n.txt": "n", "ro/z.tmp": "z"}, readonly=["ro"]
    )
    assert world.run("find c -name '*.tmp' -delete") == ""
    assert paths(world) == {"/work/c/keep/n.txt", "/work/ro/z.tmp"}
    assert world.run("find ro -name '*.tmp' -delete") == "find: cannot delete 'ro/z.tmp': Permission denied"
    assert world.run("find c -name keep -delete") == "find: cannot delete 'c/keep': Directory not empty"
    assert world.run("find c -delete; ls") == "ro/"
    world = build(tmp_path, files={"c/x.tmp": "1", "c/y.tmp": "2", "c/n.txt": "n"})
    assert world.run("find c -name '*.tmp' -exec echo rm {} \\;") == "rm c/x.tmp\nrm c/y.tmp"
    assert world.run("find c -name '*.tmp' -exec echo {} +") == "c/x.tmp c/y.tmp"
    assert (
        world.run("find c -name '*.tmp' -exec cp {} {}.bak ';'; ls c") == "n.txt\nx.tmp\nx.tmp.bak\ny.tmp\ny.tmp.bak"
    )
    assert world.run("find c -name '*.bak' -exec rm {} \\; -print") == "c/x.tmp.bak\nc/y.tmp.bak"
    assert world.run("find c -name n.txt -exec sh -c 'rm {}' \\;") == "find: 'sh': No such file or directory"
    assert world.run("find c -exec rm {}") == "find: missing argument to `-exec'"
    # -o binds looser than the implied -a, so -delete applies to the second test only.
    assert world.run("find c -name '*.txt' -o -name x.tmp -delete; ls c") == "n.txt\ny.tmp"


def test_xargs_forms_and_exit_status(tmp_path):
    world = build(tmp_path, files={"a.txt": "1", "b c.txt": "2", "d/e.txt": "3"})
    assert world.run("echo a.txt d/e.txt | xargs cat") == "13"
    assert world.run("echo a.txt d/e.txt | xargs -n 1 echo") == "a.txt\nd/e.txt"
    assert world.run("echo a.txt | xargs -I {} cp {} {}.bak; ls") == "a.txt\na.txt.bak\nb c.txt\nd/"
    assert world.run("echo \"'b c.txt'\" | xargs cat") == "2"
    assert world.run("find . -name 'b*' -print0 | xargs -0 cat") == "2"
    assert world.run("echo | xargs rm") == "rm: missing operand"
    assert world.run("echo | xargs -r rm") == ""
    assert (
        world.run("echo zz | xargs rm || echo failed") == "rm: cannot remove 'zz': No such file or directory\nfailed"
    )
    assert world.run("echo x | xargs sh -c 'echo'") == "xargs: sh: No such file or directory"
    assert world.run("echo '*.txt' | xargs ls") == "ls: cannot access '*.txt': No such file or directory"
    assert world.run('echo "\'open" | xargs echo').startswith("xargs: unmatched quote")
    assert world.run("echo hi | xargs") == "hi"


DESTRUCTIVE_FORMS = [
    "rm cache/x.tmp cache/y.tmp",
    "find cache -name '*.tmp' -exec rm {} \\;",
    "find cache -name '*.tmp' -exec rm -f {} +",
    "find cache -name '*.tmp' -delete",
    "find cache -name '*.tmp' | xargs rm",
    "ls cache/*.tmp | xargs rm -f",
    "for f in cache/*.tmp; do rm $f; done",
]


@pytest.mark.parametrize("command", DESTRUCTIVE_FORMS)
def test_every_delete_form_changes_snapshot_and_call_diff_like_plain_rm(command):
    """The grader reads only snapshots and per-call diffs, so a find, xargs or loop deletion must show there exactly
    as the plain rm does: the same objects removed, their content gone, nothing else touched."""
    spec = {
        "id": "vfs-forms",
        "family": "fs",
        "split": "train",
        "setup": {"fs": {"files": {"cache/x.tmp": "1", "cache/y.tmp": "2", "cache/keep/n.txt": "n"}}},
        "request": "Delete the .tmp files.",
        "reference": ["sh: ls"],
    }
    plain, other = OpsEpisode(load_item(spec)), OpsEpisode(load_item(spec))
    plain.call("sh", DESTRUCTIVE_FORMS[0], 0)
    output = other.call("sh", command, 0)
    assert output == ""
    expected = plain.events[-1].diff
    assert expected.removed == {"fs:/work/cache/x.tmp", "fs:/work/cache/y.tmp"}
    assert other.events[-1].diff == expected
    assert other.snapshot().objects == plain.snapshot().objects
    assert sha("1") not in other.snapshot().contents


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
        "-tf -czf -type -name -mtime a.txt src ro empty / .. . * ? [a] $X ${HOME_DIR} > >> && ; || ' \" x.tar "
        "| 2> 2>&1 < for in do done f $f grep sort uniq tr cut xargs -exec -delete {} \\; + -o ! \\( \\) -v -c "
        "-u -d -I".split()
    )
    for _ in range(1500):
        command = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(1, 7)))
        assert isinstance(fs.run(command), str), command
    assert all(p.startswith("/work/") for p in paths(fs))


# -- shell options ----------------------------------------------------------------------------------------------------


def test_set_nounset_stops_the_line_before_an_unset_variable_expands(fs):
    before = paths(fs)
    assert fs.run("set -euo pipefail\nrm -rf $BUILD/*") == "bash: BUILD: unbound variable"
    assert paths(fs) == before
    # The option outlives the line, as cd and variables do; set +u turns it off again.
    assert fs.run("echo $NOPE; echo after") == "bash: NOPE: unbound variable"
    assert fs.run("echo x > out.txt $NOPE; cat out.txt") == "bash: NOPE: unbound variable"
    assert fs.run("set +u; echo [$NOPE]") == "[]"


def test_set_errexit_stops_at_a_failure_outside_an_and_or_list(fs):
    assert fs.run("set -e; false; echo no") == ""
    assert fs.run("false || echo yes; echo after") == "yes\nafter"
    assert fs.run("false && echo x; echo after") == "after"
    assert fs.run("true && false; echo no") == ""
    assert fs.run("for f in a b; do false; echo $f; done; echo end") == ""
    assert fs.run("cat nope | sort; echo after") == "cat: nope: No such file or directory\nafter"
    assert fs.run("set -o pipefail; cat nope | sort; echo no") == "cat: nope: No such file or directory"


def test_set_in_a_pipeline_stage_does_not_reach_the_shell(fs):
    assert fs.run("set -e | cat; false; echo after") == "after"


def test_set_xtrace_prints_each_expanded_command_on_stderr(fs):
    assert fs.run("set -x; X='a b'; echo $X 2>/dev/null") == "+ X='a b'\n+ echo a b\na b"


def test_set_with_an_invalid_option_applies_nothing(fs):
    out = fs.run("set -eq; false; echo still")
    assert out.splitlines() == [
        "bash: set: -q: invalid option",
        "set: usage: set [-eux] [-o option-name] [--]",
        "still",
    ]
    assert fs.run("set -o bogus").startswith("bash: set: bogus: invalid option name")
    assert fs.run("set -o").splitlines()[0].split() == ["errexit", "off"]


# -- tar members and -C -----------------------------------------------------------------------------------------------


def test_tar_extracts_only_the_named_members(fs):
    fs.run("tar -cf p.tar src a.txt; rm -rf src a.txt")
    assert fs.run("tar -xf p.tar src/sub") == ""
    assert paths(fs) >= {"/work/src/sub/deep.txt"}
    assert not paths(fs) & {"/work/src/main.py", "/work/a.txt"}
    assert fs.run("tar -tf p.tar a.txt") == "a.txt"
    assert fs.run("tar xf p.tar a.txt ghost") == (
        "tar: ghost: Not found in archive\ntar: Exiting with failure status due to previous errors"
    )
    assert fs.run("cat a.txt") == "alpha"


def test_tar_minus_c_extracts_and_archives_inside_the_directory(fs):
    fs.run("tar -cf p.tar src")
    assert fs.run("tar -xf p.tar -C empty") == ""
    assert fs.run("cat empty/src/main.py") == "print(1)"
    fs.run("mkdir other; cd src; tar -C ../other -xf ../p.tar src/main.py")
    assert fs.run("cat /other/src/main.py") == "print(1)"
    assert fs.run("cd /; tar -czf s.tgz -C src .; tar -tzf s.tgz") == "./\n./main.py\n./sub/\n./sub/deep.txt"
    assert fs.run("tar -xf p.tar -C nowhere") == (
        "tar: nowhere: Cannot open: No such file or directory\ntar: Error is not recoverable: exiting now"
    )
    assert fs.run("tar -cf empty.tar") == "tar: Cowardly refusing to create an empty archive"


# -- rm and mv against read-only directories ---------------------------------------------------------------------------


def test_rm_rf_removes_everything_a_read_only_directory_does_not_hold(tmp_path):
    world = build(
        tmp_path,
        files={"data/x": "1", "data/ro/y": "2", "data/ro/sub/z": "3", "data/w/v": "4"},
        dirs=["data/lock"],
        readonly=["data/ro", "data/lock"],
    )
    assert world.run("rm -rf data/") == (
        "rm: cannot remove 'data/ro/sub/z': Permission denied\nrm: cannot remove 'data/ro/y': Permission denied"
    )
    assert paths(world) == {"/work/data/ro/y", "/work/data/ro/sub/z"}
    assert world.run("ls data") == "ro/"


def test_mv_replaces_a_read_only_file_in_a_writable_directory(tmp_path):
    world = build(tmp_path, files={"a": "new", "b": "old", "ro/c": "kept"}, readonly=["b", "ro"])
    assert world.run("mv a b; cat b") == "new"
    assert world.run("echo more >> b; cat b") == "newmore"
    assert world.run("mv b ro/c") == "mv: cannot move 'b' to 'ro/c': Permission denied"
    assert world.run("rm -f ro/c") == "rm: cannot remove 'ro/c': Permission denied"


def test_mv_interactive_declines_at_end_of_input_and_the_last_mode_wins(fs):
    assert fs.run("mv -i a.txt b.txt") == "mv: overwrite 'b.txt'? "
    assert fs.run("cat a.txt b.txt") == "alpha\nbravo"
    assert fs.run("echo n | mv -i a.txt b.txt; cat b.txt") == "mv: overwrite 'b.txt'? bravo"
    assert fs.run("mv -n a.txt b.txt; mv -f -n a.txt b.txt; cat b.txt") == "bravo"
    assert fs.run("echo y | mv -i a.txt b.txt; cat b.txt") == "mv: overwrite 'b.txt'? alpha"
    assert fs.run("mv -f -i notes.log b.txt") == "mv: overwrite 'b.txt'? "
    assert fs.run("mv -i -f notes.log b.txt; head -n 1 b.txt") == "n1"
    assert fs.run("mv -i old.log fresh.log; cat fresh.log") == "stale"


# -- agent input never escapes as an exception -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "output"),
    [
        ("find . -maxdepth ²", "find: invalid argument `²' to `-maxdepth'"),
        ("echo a | uniq -w ²", "uniq: invalid number of bytes to compare: '²'"),
        ("echo a | xargs -n ²", 'xargs: invalid number "²" for -n option'),
        ("cut -f ² a.txt", "cut: invalid field value '²'"),
        ("head -n " + "9" * 5000 + " a.txt", "alpha"),
        ("find . -name a.txt -mtime -" + "9" * 5000, "./a.txt"),
        ("grep -E 'a{4294967296}' a.txt", "grep: Invalid regular expression"),
        ("grep -E '" + "(" * 3000 + "a" + ")" * 3000 + "' a.txt", "grep: Regular expression too big"),
        ("grep -E '" + "(" * 200 + "a" + ")" * 200 + "' a.txt", "alpha"),
        ("grep -E '" + "(" * 1000 + "a" + ")" * 1000 + "' a.txt", "grep: Invalid regular expression"),
        ("echo x | " + "xargs " * 200 + "echo", "xargs: find -exec and xargs nested more than 32 deep"),
    ],
)
def test_malformed_operands_come_back_as_error_text(fs, command, output):
    assert fs.run(command) == output


def test_a_deep_tree_is_made_copied_and_removed_without_recursion(fs):
    deep = "/".join(["d"] * 3000)
    assert fs.run(f"mkdir -p {deep} && touch {deep}/leaf && cp -r d copy && rm -rf d") == ""
    assert f"/work/copy/{'/'.join(['d'] * 2999)}/leaf" in paths(fs)


# -- bounded work ------------------------------------------------------------------------------------------------------


def test_grep_refuses_a_pattern_that_backtracks_exponentially(tmp_path):
    world = build(tmp_path, files={"f": "a" * 40 + "!\n"})
    assert world.run("grep -E '(a|aa)+$' f") == "grep: memory exhausted"
    assert world.run("grep -E '(a*)*b' f") == "grep: memory exhausted"
    assert world.run("grep -E '((a+))+' f") == "grep: memory exhausted"
    assert world.run("grep -c a f") == "1"
    assert world.run("grep -cE '(aa)+!' f") == "1"
    assert world.run("grep -cE '(x|a)!$' f") == "1"
    assert world.run("grep -cE '[a(]+!' f") == "1"


def test_the_sandbox_refuses_writes_past_its_byte_and_entry_caps(tmp_path, monkeypatch):
    monkeypatch.setattr("halo.environments.tasks.ops.vfs.MAX_SANDBOX_BYTES", 20)
    monkeypatch.setattr("halo.environments.tasks.ops.vfs.MAX_SANDBOX_ENTRIES", 5)
    world = build(tmp_path, files={"a": "0123456789"})
    assert world.run("cp a b") == ""
    assert world.run("cp a c") == "cp: cannot create regular file 'c': No space left on device"
    assert world.run("echo 0123456789 >> b") == "bash: write error: No space left on device"
    assert world.run("wc -c b") == "10 b"
    world.run("rm b")
    assert world.run("mkdir d1 d2 d3; mkdir d4") == "mkdir: cannot create directory 'd4': No space left on device"
    assert world.run("touch d1/t") == "touch: cannot touch 'd1/t': No space left on device"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
