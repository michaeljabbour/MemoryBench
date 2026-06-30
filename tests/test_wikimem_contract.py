"""Offline contract test for the WikiMem baseline.

Runs with real Whoosh + a FAKE backbone LLM (no vLLM/GPU needed). Skips cleanly
where Whoosh isn't installed. Exercises the harness entry points and the two
properties that distinguish WikiMem from the retrieval baselines:
  * consolidation routes repeated feedback into ONE bounded page (not one-per-dialog)
  * an empty rewrite is reverted (keep/revert) and never written
  * generate_response reconstructs the answer from consolidated pages
"""
import pytest

pytest.importorskip("whoosh")

from src.agent import wikimem as w  # noqa: E402


class _FakeLLM:
    def __init__(self, page_text="- prefer concise answers; cite sources"):
        self.page_text = page_text
        self.calls = 0
        self.last_prompt = ""

    def generate_response(self, messages, **kwargs):
        self.calls += 1
        system = messages[0]["content"] if messages else ""
        self.last_prompt = messages[-1]["content"] if messages else ""
        if "LESSONS page" in system:  # the consolidation call
            return self.page_text
        return "FINAL ANSWER"


def _agent(
    tmp_path, monkeypatch, *, consolidate=True, route_threshold=1.0,
    page_text="- be concise; cite sources",
):
    fake = _FakeLLM(page_text=page_text)
    monkeypatch.setattr(w.LlmFactory, "create", staticmethod(lambda **kw: fake))
    cfg = w.WikiMemAgentConfig(
        memory_cache_dir=str(tmp_path),
        consolidate=consolidate,
        route_threshold=route_threshold,
    )
    return w.WikiMemAgent(cfg), fake


def _feedback(topic, note):
    return [
        {"role": "user", "content": topic},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": f"feedback: {note}"},
    ]


def test_consolidation_keeps_one_bounded_page(tmp_path, monkeypatch):
    # route_threshold=0.0 isolates the merge MECHANISM from BM25 score magnitude:
    # any matching page is reconsolidated rather than appended as a new one.
    agent, _ = _agent(tmp_path, monkeypatch, route_threshold=0.0)
    agent.add_conversation_to_memory(_feedback("answering style", "be concise"), 0)
    agent.add_conversation_to_memory(_feedback("answering style", "cite sources"), 1)
    recs = agent.export_memory_records()
    # routed + rewritten into a single page, not two appended records
    assert len(recs) == 1


def test_empty_rewrite_is_reverted(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, page_text="   ")  # gate: empty -> keep/revert
    agent.add_conversation_to_memory(_feedback("anything", "noise"), 0)
    assert agent.export_memory_records() == []


def test_generate_reconstructs_from_pages(tmp_path, monkeypatch):
    agent, fake = _agent(tmp_path, monkeypatch, page_text="- be concise; cite sources")
    agent.add_conversation_to_memory(_feedback("answering style", "be concise"), 0)
    out = agent.generate_response([{"role": "user", "content": "how should I cite sources?"}])
    assert out == "FINAL ANSWER"
    assert "Consolidated lessons" in fake.last_prompt  # the page was injected


def test_ablation_appends_raw_per_dialog(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, consolidate=False)
    agent.add_conversation_to_memory(_feedback("topic a", "x"), 0)
    agent.add_conversation_to_memory(_feedback("topic b", "y"), 1)
    assert len(agent.export_memory_records()) == 2  # one raw page per dialog
