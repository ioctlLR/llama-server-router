"""
The per-engine stats adapters, pinned against recorded engine replies

tests/fixtures/engine_stats/ holds llama.cpp 27c7a769d's /metrics and /slots
and Strata 0.1.41's JSON /metrics, Prometheus /metrics and /slots, each
written from the code that serializes it (see the fixtures' README). If an
engine renames a field, these are the tests that should say so.
"""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

import engine_stats as es

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "engine_stats"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def test_llamacpp_metrics_parse_into_typed_families() -> None:
    """Every llamacpp: family keeps its TYPE and HELP; the per-position counter keeps its label"""
    fams = es.parse_prometheus(fixture("llamacpp-metrics.txt"))
    assert fams["llamacpp:prompt_tokens_total"].type == "counter"
    assert fams["llamacpp:predicted_tokens_seconds"].type == "gauge"
    assert fams["llamacpp:requests_deferred"].help == "Number of requests deferred"
    per_pos = fams["llamacpp:spec_decode_num_accepted_tokens_per_pos_total"]
    assert [(labels, value) for _, labels, value in per_pos.samples] == [({"position": "0"}, 1702.0),
                                                                        ({"position": "1"}, 1042.0)]
    assert len(fams) == 16


def test_llamacpp_stats() -> None:
    """Phase from the slots, throughput from the gauges, totals net of the cache, drafts, the fullest slot"""
    s = es.llamacpp_stats(fixture("llamacpp-metrics.txt"), json.loads(fixture("llamacpp-slots.json")))
    assert s["phase"] == "generating"
    assert s["tok_s"] == pytest.approx(61.2337)
    assert s["prefill_tok_s"] == pytest.approx(1521.18)
    assert (s["processing"], s["queued"]) == (1, 2)
    assert s["slots"]["total"] == 3 and s["slots"]["busy"] == 1
    first, second, unused = s["slots"]["items"]
    assert first == {"id": 0, "n_ctx": 32768, "busy": True, "phase": "generating", "tokens": 14872,
                     "fill": round(14872 / 32768, 4), "prompt_processed": 1203, "prompt_cached": 13417,
                     "generated": 252, "remaining": -1, "speculative": True}
    assert second["phase"] == "idle" and second["tokens"] == 6040 and second["remaining"] == 3855
    assert unused["tokens"] is None and unused["fill"] is None and unused["phase"] == "idle"
    assert s["kv_fill"] == first["fill"]
    assert s["totals"] == {"requests": None, "prompt_tokens": 18934, "cached_tokens": 41210,
                           "predicted_tokens": 6021, "prompt_s": pytest.approx(12.4471),
                           "predicted_s": pytest.approx(98.3305)}
    assert s["draft"] == {"drafted": 3920, "accepted": 2744, "acceptance": round(2744 / 3920, 4)}
    assert s["extras"]["accepted_per_position"] == [1702, 1042]
    assert s["extras"]["n_tokens_max"] == 21877


def test_llamacpp_reading_and_idle_phases() -> None:
    """A processing slot that has decoded nothing is reading its prompt; tok/s is shown only while generating"""
    slots = json.loads(fixture("llamacpp-slots.json"))
    slots[0]["next_token"][0]["n_decoded"] = 0
    s = es.llamacpp_stats(fixture("llamacpp-metrics.txt"), slots)
    assert s["phase"] == "reading" and s["tok_s"] is None and s["prefill_tok_s"] == pytest.approx(1521.18)
    for slot in slots:
        slot["is_processing"] = False
    idle = es.llamacpp_stats(fixture("llamacpp-metrics.txt"), slots)
    assert idle["phase"] == "idle" and idle["tok_s"] is None and idle["prefill_tok_s"] is None


def test_llamacpp_without_drafts_or_replies() -> None:
    """No drafting means no draft block; nothing read means empty, not a crash"""
    text = "\n".join(l for l in fixture("llamacpp-metrics.txt").splitlines() if "spec_decode" not in l)
    assert es.llamacpp_stats(text, [])["draft"] is None
    empty = es.llamacpp_stats(None, None)
    assert empty["phase"] == "idle" and empty["slots"] is None and empty["totals"]["prompt_tokens"] is None


def test_strata_stats() -> None:
    """live.* for the phase and rates, totals net of reused, the request table and conversation cache as extras"""
    s = es.strata_stats(json.loads(fixture("strata-metrics.json")), json.loads(fixture("strata-slots.json")))
    assert s["phase"] == "generating"
    assert (s["tok_s"], s["prefill_tok_s"]) == (38.7, 811.0)
    assert (s["processing"], s["queued"]) == (1, 1)
    assert s["slots"] == {"total": 1, "busy": 1, "items": [
        {"id": 0, "n_ctx": 65536, "busy": True, "phase": "generating", "tokens": 9184,
         "fill": round(9184 / 65536, 4), "generated": None, "tok_s": None}]}
    assert s["kv_fill"] == round(9184 / 65536, 4)
    assert s["totals"] == {"requests": 2, "prompt_tokens": 10931 - 8102, "cached_tokens": 8102,
                           "predicted_tokens": 1335, "prompt_s": pytest.approx(3.7217),
                           "predicted_s": pytest.approx(36.5556)}
    assert s["draft"] == {"drafted": 1703, "accepted": 1179, "acceptance": round(1179 / 1703, 4)}
    x = s["extras"]
    assert x["phase"] == "answering" and x["generated"] == 153 and x["max_tokens"] == 8192
    assert [r["hit_rate"] for r in x["requests"]] == [0.912, 0.874]
    assert x["requests"][1]["pcie_share"] == 0.041 and set(x["requests"][0]) == set(es.STRATA_REQUEST_KEYS)
    assert x["conversation_cache"]["parked"] == 2 and x["conversation_cache"]["enabled"] is True
    assert x["engine"]["expert_slots"] == 13215 and x["engine"]["version"] == "0.1.41"
    assert "hardware" not in s and "hardware" not in x, "the router's own GPU monitor covers the hardware"


def test_strata_batch_slots_take_the_live_slot_state() -> None:
    """With --batch, /metrics' live.slots says which slot reads and which generates"""
    metrics = json.loads(fixture("strata-metrics.json"))
    metrics["live"].update(parallel=2, running=2, waiting=1, slots=[
        {"slot": 0, "state": "reading", "prompt_tokens": 400, "generated": 0, "elapsed_s": 0.3, "tok_s": None},
        {"slot": 1, "state": "generating", "prompt_tokens": 900, "generated": 77, "elapsed_s": 2.0, "tok_s": 31.5}])
    slots = [{"id": 0, "n_ctx": 65536, "is_processing": True, "n_prompt_tokens": 400},
             {"id": 1, "n_ctx": 65536, "is_processing": True, "n_prompt_tokens": 900}]
    s = es.strata_stats(metrics, slots)
    assert [i["phase"] for i in s["slots"]["items"]] == ["reading", "generating"]
    assert s["slots"]["items"][1]["tok_s"] == 31.5
    assert (s["processing"], s["queued"]) == (2, 2)


def test_strata_prometheus_relabels_with_model_and_port() -> None:
    """Strata's own families, histograms included, gain the router's model and port labels"""
    fams = es.relabel(es.parse_prometheus(fixture("strata-metrics.prom")), {"model": "swift", "port": "9001"})
    hist = fams["vllm:time_to_first_token_seconds"]
    assert hist.type == "histogram"
    names = {n for n, _, _ in hist.samples}
    assert names == {"vllm:time_to_first_token_seconds_bucket", "vllm:time_to_first_token_seconds_sum",
                     "vllm:time_to_first_token_seconds_count"}
    for _, labels, _ in hist.samples:
        assert labels["model"] == "swift" and labels["port"] == "9001" and labels["model_name"] == "strata-swift-iq3_s"
    states = {l["state"]: v for _, l, v in fams["strata:live_state"].samples}
    assert states == {"unloaded": 0, "idle": 0, "reading": 0, "generating": 1}


def test_render_round_trips_and_merges_families() -> None:
    """Two replicas' families merge into one HELP/TYPE each, and the text parses back to the same samples"""
    a = es.relabel(es.parse_prometheus(fixture("llamacpp-metrics.txt")), {"model": "A", "port": "1"})
    b = es.relabel(es.parse_prometheus(fixture("llamacpp-metrics.txt")), {"model": "B", "port": "2"})
    text = es.render_prometheus(es.merge_families([a, b]).values())
    assert text.count("# TYPE llamacpp:prompt_tokens_total counter") == 1
    back = es.parse_prometheus(text)
    assert [l["model"] for _, l, _ in back["llamacpp:prompt_tokens_total"].samples] == ["A", "B"]
    assert back["llamacpp:prompt_seconds_total"].samples[0][2] == pytest.approx(12.4471)
    assert es.render_prometheus([es.Family("x_total", "counter", "", [("x_total", {"l": 'a"b\\'}, 1.0)])]) == \
        '# TYPE x_total counter\nx_total{l="a\\"b\\\\"} 1\n'


def test_reader_caches_one_read_per_ttl_and_sends_model_to_llamacpp() -> None:
    """Concurrent readers share one fetch; llama.cpp is asked with ?model=, Strata without; a failure is reported"""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.url.port}{request.url.path}?{request.url.query.decode()}")
        if request.url.port == 1:
            if request.url.path == "/metrics":
                return httpx.Response(200, text=fixture("llamacpp-metrics.txt"))
            return httpx.Response(200, json=json.loads(fixture("llamacpp-slots.json")))
        if request.url.port == 2:
            if request.url.path == "/metrics":
                return httpx.Response(200, json=json.loads(fixture("strata-metrics.json")))
            return httpx.Response(200, json=json.loads(fixture("strata-slots.json")))
        return httpx.Response(401, json={"error": "no key"})

    now = [0.0]
    reader = es.StatsReader(lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler), **kw),
                            ttl_s=1.0, clock=lambda: now[0])
    refs = [es.ReplicaRef(1, "A", es.LLAMA_CPP), es.ReplicaRef(2, "S", es.STRATA), es.ReplicaRef(3, "C", es.LLAMA_CPP)]

    async def go():
        first, second = await asyncio.gather(reader.read(refs), reader.read(refs))
        return first, second

    first, second = asyncio.run(go())
    assert first == second
    assert sorted(calls) == ["1/metrics?model=A", "1/slots?model=A", "2/metrics?", "2/slots?",
                             "3/metrics?model=C", "3/slots?model=C"]
    a, s, c = first
    assert a["ok"] and a["stats"]["phase"] == "generating"
    assert s["ok"] and s["stats"]["extras"]["requests"][0]["hit_rate"] == 0.912
    assert not c["ok"] and c["stats"] is None and "HTTP 401" in c["error"]
    now[0] = 2.0
    asyncio.run(reader.read(refs[:1]))
    assert len(calls) == 8, "past the TTL the replica is read again"


def test_strata_rows_and_prometheus_text_are_safe_and_shared() -> None:
    """Non-numbers in a Strata row become None; its Prometheus text is read once per TTL like the stats"""
    metrics = json.loads(fixture("strata-metrics.json"))
    metrics["requests"][0]["hit_rate"] = "0.9"
    metrics["requests"][1]["pcie_share"] = float("nan")
    rows = es.strata_stats(metrics, [])["extras"]["requests"]
    assert rows[0]["hit_rate"] is None and rows[1]["pcie_share"] is None and rows[0]["finish"] == "stop"

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.query.decode())
        return httpx.Response(200, text=fixture("strata-metrics.prom"))

    reader = es.StatsReader(lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler), **kw),
                            ttl_s=1.0, clock=lambda: 0.0)
    ref = es.ReplicaRef(2, "S", es.STRATA)

    async def go():
        return await asyncio.gather(reader.prometheus([ref]), reader.prometheus([ref]))

    a, b = asyncio.run(go())
    assert calls == ["format=prometheus"], "two scrapes within the TTL shared one fetch"
    assert a["vllm:generation_tokens_total"].samples == b["vllm:generation_tokens_total"].samples
