"""End-to-end tests for the HTTP API.

One demo run is executed for the whole module and then interrogated: the pipeline
is the slow part, and every assertion here is about what the API does with its
output rather than about the science, which the other suites cover.
"""

from __future__ import annotations

import os
import tempfile
import time

import pytest

pytest.importorskip("fastapi", reason="the server extra is not installed")
pytest.importorskip("httpx", reason="fastapi's TestClient needs httpx")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client():
    """A client on a throwaway workspace, so tests never touch ~/.beacon."""
    tmp = tempfile.TemporaryDirectory()
    os.environ["BEACON_WORKSPACE"] = tmp.name
    os.environ["BEACON_ALLOW_NETWORK"] = "0"

    from beacon.server.config import get_settings

    get_settings.cache_clear()
    from beacon.server.app import create_app

    with TestClient(create_app()) as c:
        yield c
    tmp.cleanup()


@pytest.fixture(scope="module")
def run_id(client):
    r = client.post("/api/demo", json={"name": "api test"})
    assert r.status_code in (200, 201), r.text
    rid = r.json()["run_id"]

    for _ in range(120):
        status = client.get(f"/api/runs/{rid}").json()["status"]
        if status in ("succeeded", "failed"):
            break
        time.sleep(0.25)
    assert status == "succeeded", client.get(f"/api/runs/{rid}").json().get("error")
    return rid


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_landscape_spans_the_whole_protein(client, run_id):
    """Uncovered residues are part of the answer, so they must be in the payload."""
    d = client.get(f"/api/runs/{run_id}/landscape").json()
    assert len(d["residues"]) == d["protein_length"]
    assert 0 < d["n_covered"] < d["protein_length"]

    positions = [r["protein_pos"] for r in d["residues"]]
    assert positions == sorted(positions)
    assert positions[0] == 1

    uncovered = [r for r in d["residues"] if not r["covered"]]
    assert uncovered, "the demo library does not reach every residue"
    assert all(r["z_meta"] is None for r in uncovered)


def test_landscape_reports_hit_attribution(client, run_id):
    """A hit whose every edit is silent must be flagged, with its driver named."""
    d = client.get(f"/api/runs/{run_id}/landscape").json()
    hits = [r for r in d["residues"] if r["is_hit"]]
    assert hits

    inherited = [r for r in hits if r["attribution"] == "inherited"]
    assert inherited, "the demo contains bystander-only hits; they should be marked"
    assert d["n_inherited"] == len(inherited)

    for r in inherited:
        # Parsed from the stored ";"-joined string into real integers.
        assert isinstance(r["driver_positions"], list)
        assert all(isinstance(p, int) for p in r["driver_positions"])
        assert r["protein_pos"] not in r["driver_positions"]

    assert all(r["attribution"] == "own" for r in hits if r not in inherited)


def test_hits_table_filters_on_attribution(client, run_id):
    base = client.get(f"/api/runs/{run_id}/tables/hits",
                      params={"where": '{"is_hit": true}', "limit": 1}).json()
    own = client.get(f"/api/runs/{run_id}/tables/hits",
                     params={"where": '{"is_hit": true, "attribution": "own"}',
                             "limit": 1}).json()
    landscape = client.get(f"/api/runs/{run_id}/landscape").json()
    assert base["total"] - own["total"] == landscape["n_inherited"]


def test_table_rejects_unknown_name(client, run_id):
    assert client.get(f"/api/runs/{run_id}/tables/etc_passwd").status_code == 404


def test_residue_detail_carries_evidence(client, run_id):
    d = client.get(f"/api/runs/{run_id}/landscape").json()
    pos = next(r["protein_pos"] for r in d["residues"] if r["is_hit"])
    detail = client.get(f"/api/runs/{run_id}/residues/{pos}").json()
    assert detail["protein_pos"] == pos
    assert detail["narrative"]
    assert detail["per_screen"]


def test_run_inputs_cannot_escape_the_project(client):
    """File ids are the only way to name an input; host paths must not be accepted."""
    pid = client.post("/api/projects", json={"name": "escape"}).json()["id"]
    r = client.post(f"/api/projects/{pid}/runs", json={
        "fasta_id": "../../../../etc/passwd",
        "gtf_id": "x", "library_id": "y", "screens_id": "z",
    })
    assert r.status_code in (400, 404, 422)
