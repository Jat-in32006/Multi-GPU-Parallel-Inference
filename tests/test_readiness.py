"""Topology parsing (hand-written fixtures in the documented `nvidia-smi topo -m` layout; not real captures) and model checks."""
import pytest

from server.readiness import check, check_model, link_class, parse_topology

NVLINK4 = """\
        GPU0    GPU1    GPU2    GPU3    CPU Affinity    NUMA Affinity
GPU0     X      NV4     NV4     NV4     0-31    0
GPU1    NV4      X      NV4     NV4     0-31    0
GPU2    NV4     NV4      X      NV4     0-31    0
GPU3    NV4     NV4     NV4      X      0-31    0

Legend:
  X    = Self
  NV#  = Connection traversing a bonded set of # NVLinks
"""
PCIE4 = """\
        GPU0    GPU1    GPU2    GPU3    CPU Affinity
GPU0     X      PHB     SYS     SYS     0-15
GPU1    PHB      X      SYS     SYS     0-15
GPU2    SYS     SYS      X      PIX     16-31
GPU3    SYS     SYS     PIX      X      16-31
"""


def test_parse_nvlink_box():
    t = parse_topology(NVLINK4)
    assert t["n"] == 4 and t["matrix"][0][1] == "NV4" and t["matrix"][2][2] == "X"
    assert len(t["nvlink_pairs"]) == 6 and t["pcie_pairs"] == []
    assert t["kinds"][0][1] == "NVLink (4 links)"


def test_parse_pcie_box_with_mixed_links():
    t = parse_topology(PCIE4)
    assert t["n"] == 4 and t["nvlink_pairs"] == []
    kinds = {tuple(p[:2]): p[2] for p in t["pcie_pairs"]}
    assert kinds[(0, 1)] == "PHB" and kinds[(2, 3)] == "PIX" and kinds[(0, 2)] == "SYS"
    assert link_class("SYS").startswith("across CPU sockets")


@pytest.mark.parametrize("bad", ["", "no gpus here", "GPU0\nnothing"])
def test_parse_rejects_garbage(bad):
    assert parse_topology(bad) is None


def test_check_structure_and_ready_flag_is_consistent():
    r = check()
    assert {"ready", "blockers", "checks", "gpus", "topology", "gpu_count"} <= set(r)
    ids = {c["id"] for c in r["checks"]}
    assert {"torch", "cuda", "nccl", "transformers", "results"} <= ids
    cuda = next((c for c in r["checks"] if c["id"] == "cuda"), None)
    if cuda is None or cuda["status"] != "ok":
        assert r["ready"] is False  # never report ready without >= 2 visible CUDA GPUs


def tiny_model(tmp_path, **kw):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(hidden_size=64, intermediate_size=176, num_hidden_layers=2, num_attention_heads=8,
                                   num_key_value_heads=4, vocab_size=130, **kw)
    transformers.LlamaForCausalLM(cfg).save_pretrained(str(tmp_path))
    return str(tmp_path)


def test_check_model_ok_and_tp_divisibility(tmp_path):
    path = tiny_model(tmp_path)
    ok = {c["id"]: c["status"] for c in check_model(path, 2)}
    assert ok == {"model_files": "ok", "model_arch": "ok", "model_tp": "ok"}
    bad = {c["id"]: c["status"] for c in check_model(path, 3)}
    assert bad["model_tp"] == "fail"


def test_check_model_unsupported_rope_and_hub_id(tmp_path):
    path = tiny_model(tmp_path, rope_parameters={"rope_type": "linear", "factor": 2.0, "rope_theta": 10000.0})
    assert {c["id"]: c["status"] for c in check_model(path, 2)}["model_arch"] == "fail"
    assert check_model("some-org/some-model", 2)[0]["status"] == "info"  # not a local directory: reported, not fetched
