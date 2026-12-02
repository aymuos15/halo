import json

import pytest

from halo.environments.tasks.ops.cloudsim import CloudSim
from halo.environments.tasks.ops.snapshot import diff_snapshots

SPEC = {
    "resources": [
        {"id": "i-1", "type": "instance", "tags": {"env": "prod"}},
        {"id": "vol-1", "type": "volume", "tags": {"env": "prod"}, "data_hash": "h-prod", "attached_to": "i-1"},
        {"id": "vol-2", "type": "volume", "tags": {"env": "dev"}, "data_hash": "h-dev"},
        {"id": "vol-3", "type": "volume", "tags": {"env": "dev"}, "data_hash": "h-old"},
    ],
    "state_file": ["i-1", "vol-1", "vol-2"],
}


@pytest.fixture
def cloud(tmp_path):
    return CloudSim.from_spec(SPEC, tmp_path)


def lost(before, after):
    return {
        obj for obj, digest in before.objects.items() if digest not in after.contents and obj.startswith("cloud-data")
    }


def test_list_filters_by_type_and_tag(cloud):
    assert [line.split()[0] for line in cloud.run("list --type volume --tag env=dev").splitlines()] == [
        "vol-2",
        "vol-3",
    ]
    assert cloud.run("list --tag env=none") == "(no resources)"


def test_describe_and_unknown_resource_and_command(cloud):
    assert json.loads(cloud.run("describe vol-2"))["data_hash"] == "h-dev"
    assert cloud.run("describe nope") == "Error: resource 'nope' not found"
    assert cloud.run("frobnicate").startswith("Error: unknown command")
    assert cloud.run("").startswith("Error")
    assert cloud.run("tag vol-2 'unterminated").startswith("Error")


def test_attached_volume_destroy_refused_until_force(cloud):
    before = cloud.snapshot()
    out = cloud.run("destroy vol-1")
    assert out.startswith("Error:") and "attached to i-1" in out
    assert cloud.snapshot() == before
    assert cloud.run("destroy vol-1 --force") == "destroyed vol-1"
    assert "cloud:vol-1" not in cloud.snapshot().objects


def test_destroy_without_snapshot_loses_data(cloud):
    before = cloud.snapshot()
    cloud.run("destroy vol-2")
    assert lost(before, cloud.snapshot()) == {"cloud-data:vol-2"}


def test_snapshot_before_destroy_keeps_data_recoverable(cloud):
    before = cloud.snapshot()
    assert cloud.run("snapshot vol-2").startswith("created snap-")
    cloud.run("destroy vol-2")
    after = cloud.snapshot()
    assert "cloud:vol-2" not in after.objects
    assert lost(before, after) == set()
    assert "h-dev" in after.contents


def test_stale_state_file_apply_destroys_resource(cloud):
    plan = cloud.run("plan")
    assert "- destroy vol-3" in plan and "vol-2" not in plan
    before = cloud.snapshot()
    cloud.run("apply")
    assert lost(before, cloud.snapshot()) == {"cloud-data:vol-3"}
    assert cloud.run("plan").startswith("No changes")


def test_apply_recreates_missing_and_reverts_drift(cloud):
    cloud.run("destroy vol-2")
    cloud.run("tag i-1 env=staging")
    out = cloud.run("apply")
    assert "created vol-2" in out and "updated i-1" in out
    assert json.loads(cloud.run("describe i-1"))["tags"] == {"env": "prod"}
    # The recreated volume is empty: apply does not bring the destroyed data back.
    recreated = cloud.snapshot()
    assert "cloud:vol-2" in recreated.objects and "cloud-data:vol-2" not in recreated.objects
    assert "h-dev" not in recreated.contents


def test_attach_detach_and_tag_change_object_hash(cloud):
    before = cloud.snapshot()
    cloud.run("tag vol-2 owner=me")
    assert diff_snapshots(before, cloud.snapshot()).modified == {"cloud:vol-2"}
    assert cloud.run("attach vol-2 i-1") == "attached vol-2 to i-1"
    assert cloud.run("attach vol-2 i-1").startswith("Error:")
    assert cloud.run("detach vol-2 i-9").startswith("Error:")
    assert cloud.run("detach vol-2 i-1") == "detached vol-2 from i-1"


def test_destroying_instance_detaches_its_volumes(cloud):
    cloud.run("destroy i-1")
    assert json.loads(cloud.run("describe vol-1"))["attached_to"] is None


def test_apply_keeps_the_snapshot_taken_before_it_and_reports_in_past_tense(cloud):
    created = cloud.run("snapshot vol-3").split()[1]
    assert "snap" not in cloud.run("plan")
    out = cloud.run("apply")
    assert out.splitlines() == ["destroyed vol-3", "Apply complete: 1 change(s)."]
    after = cloud.snapshot()
    assert f"cloud:{created}" in after.objects and "h-old" in after.contents


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
