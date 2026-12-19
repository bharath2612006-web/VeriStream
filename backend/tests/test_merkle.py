import json
from pathlib import Path

from backend.app import crypto, merkle

V = json.loads((Path(__file__).parent / "vectors.json").read_text())
LEAVES = [bytes.fromhex(h) for h in V["leaves"]]


def test_root_matches_browser():
    assert merkle.root(LEAVES).hex() == V["root"]


def test_inclusion_matches_browser():
    root = bytes.fromhex(V["root"])
    for case in V["inclusion"]:
        proof = merkle.inclusion_proof(LEAVES, case["index"])
        assert [p.hex() for p in proof] == case["proof"]
        assert merkle.verify_inclusion(case["index"], len(LEAVES), LEAVES[case["index"]], proof, root)


def test_consistency_matches_browser():
    root = bytes.fromhex(V["root"])
    for case in V["consistency"]:
        proof = merkle.consistency_proof(LEAVES, case["first"])
        assert [p.hex() for p in proof] == case["proof"]
        assert merkle.verify_consistency(case["first"], len(LEAVES), bytes.fromhex(case["first_root"]), root, proof)


def test_exhaustive_small_trees():
    for n in range(1, 25):
        leaves = [merkle.leaf_hash(f"x{i}".encode()) for i in range(n)]
        root = merkle.root(leaves)
        for m in range(n):
            assert merkle.verify_inclusion(m, n, leaves[m], merkle.inclusion_proof(leaves, m), root)
        for m in range(1, n + 1):
            p = merkle.consistency_proof(leaves, m)
            assert merkle.verify_consistency(m, n, merkle.root(leaves[:m]), root, p)
            if m < n:
                forged = [merkle.leaf_hash(b"evil")] + leaves[1:]
                assert not merkle.verify_consistency(m, n, merkle.root(leaves[:m]), merkle.root(forged), p)


def test_canonical_json_and_signature_match_browser():
    assert crypto.canonical(V["canonical"]["doc"]).decode() == V["canonical"]["text"]
    import base64
    sig = base64.b64encode(bytes.fromhex(V["ed25519"]["signature"])).decode()
    msg = crypto.canonical(V["canonical"]["doc"])
    assert crypto.verify(V["ed25519"]["public"], sig, msg)
    assert not crypto.verify(V["ed25519"]["public"], sig, msg + b" ")
