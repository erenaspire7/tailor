import json

import pytest

from tailor.job import Job
from tailor.machine import Local, MachineError
from tailor.predict import estimate


def sample(layers, peak, step, limit=100):
    return {"layers": layers, "peak_bytes": peak, "reserved_bytes": peak + 5, "step_s": step, "total_layers": 32, "limit_bytes": limit}


def test_separates_fixed_cost_from_layers():
    e = estimate(sample(2, 14, 0.3), sample(6, 22, 0.7))
    assert e.peak_bytes == 10 + 32 * 2
    assert e.step_s == pytest.approx(0.1 + 32 * 0.1)
    assert e.verdict == "fits" and e.layers_that_fit == 32


def test_says_how_many_layers_fit_when_not_all_do():
    e = estimate(sample(2, 14, 0.3, 50), sample(6, 22, 0.7, 50))
    assert e.verdict == "doesn't fit" and e.layers_that_fit == 17


def test_admits_when_the_limit_falls_inside_the_uncertain_part():
    e = estimate(sample(2, 14, 0.3, 76), sample(6, 22, 0.7, 76))
    assert e.peak_bytes == 74 and e.safe_bytes == 79
    assert e.verdict == "too close to call"


@pytest.fixture
def tiny(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 32,
        "intermediate_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4, "vocab_size": 128,
    }))
    return Job(model=str(tmp_path), seq_len=16, dtype="float32").to_dict()


def test_daemon_survives_bad_requests_and_still_works(tiny):
    with Local() as m:
        with pytest.raises(MachineError, match="KeyError"):
            m.call("nonsense")
        with pytest.raises(MachineError):
            m.call("probe", job={**tiny, "model": "/does/not/exist"})
        assert m.call("profile")["limit_bytes"] > 0
        short = m.call("probe", job=tiny, layers=1)
        whole = m.call("probe", job=tiny)
    assert short["layers"] == 1 and whole["layers"] == whole["total_layers"] == 3
    assert whole["fits"] and whole["step_s"] > 0


def test_a_dead_daemon_is_reported():
    m = Local()
    m._p.kill()
    m._p.wait()
    with pytest.raises(MachineError, match="gone"):
        m.call("profile")
    m.stop()
