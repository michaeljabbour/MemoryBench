"""
WikiMem — a *generative-memory* baseline for MemoryBench.

Where SkillMem distils each feedback dialog into one appended skill, WikiMem tests
the Karpathy "LLM-wiki" thesis: memory is a small, evolving set of CONSOLIDATED
pages the model RECONSTRUCTS from — not a growing pile of records it retrieves.

The contrast under test (all three share the same backbone LLM + Whoosh BM25):

    BM25 / skillmem_raw : store raw text, retrieve chunks            (retrieval)
    skillmem            : distil 1 skill per dialog, append          (procedural retrieval)
    wikimem             : REWRITE a topic page integrating each new  (generative memory)
                          dialog (reconsolidation), bounded store,
                          reconstruct the answer from pages

Design:
1. Declarative index — corpus/episodic facts (LoCoMo/DialSim), added directly, no
   LLM call (latency parity with the other baselines on the corpus channel).
2. Lesson pages — the procedural channel. Each feedback dialog is ROUTED (BM25) to
   the nearest existing page; the LLM REWRITES that page integrating the new
   dialog (or starts a new page). `update_document` keeps ONE row per page, so the
   store is bounded by #topics, not #dialogs — and a frozen gate reverts an empty
   rewrite (keep/revert) so a bad pass cannot poison the page.
3. Reconstruct — retrieve lesson pages + declarative chunks, token-bound, and let
   the backbone LLM generate the answer from them.

`wikimem_raw` (consolidate=False) ablates the rewrite: it appends the raw dialog
as a page, isolating the value of consolidation vs. mere procedural retrieval.
Self-contained: no services beyond the LLM every baseline already uses.
"""
import os
from typing import Dict, List, Literal, Optional, Union

import whoosh
import whoosh.index
from pydantic import BaseModel, Field
from whoosh.fields import ID, TEXT, Schema
from whoosh.qparser import OrGroup, QueryParser

from src.agent.base_agent import BaseAgent
from src.llms import LlmFactory

_CONSOLIDATE_SYSTEM = """You maintain a compact LESSONS page that an AI assistant reuses to do \
better on future tasks. You are given the CURRENT page (may be empty) and a NEW interaction with \
user feedback. Rewrite the page so it INTEGRATES the new feedback — do not append a transcript.

Rules:
- Output the COMPLETE rewritten page as a short list of imperative, generalizable directives
  ("do X; avoid Y"), each reusable across similar tasks, not tied to one exact question.
- INTEGRATE and reconcile. If the new feedback contradicts the page, keep the latest coherent
  guidance and drop the stale version. Merge near-duplicates.
- FAITHFUL, not creative: never invent guidance the feedback does not support; preserve negations.
- Keep it tight. Prefer the most useful directives; let weak/rarely-relevant ones fall away.
- Output ONLY the page text. No preamble, no commentary, no headings."""


class WikiMemAgentConfig(BaseModel):
    llm_provider: Literal["openai", "vllm", "anthropic"] = Field(
        default="openai", description="The LLM provider to use for the agent."
    )
    llm_config: dict = Field(
        default_factory=dict, description="Configuration parameters for the LLM."
    )
    memory_cache_dir: str = Field(
        default="./wikimem_index",
        description="Directory holding the declarative and lesson-page indexes.",
    )
    retrieve_k: int = Field(
        default=5, description="Top declarative chunks to retrieve at inference."
    )
    lesson_k: int = Field(
        default=3, description="Top lesson pages to retrieve at inference."
    )
    consolidate: bool = Field(
        default=True,
        description="If True, the LLM rewrites a topic page integrating each feedback dialog "
        "(generative memory). If False, append the raw dialog as a page (ablation).",
    )
    route_threshold: float = Field(
        default=1.0,
        description="BM25 score above which a new dialog is merged into the nearest existing "
        "lesson page (reconsolidation) rather than starting a new page.",
    )
    max_page_chars: int = Field(
        default=4000, description="Hard cap on a single lesson page (bounded growth)."
    )
    max_context_chars: int = Field(
        default=6000, description="Hard cap on injected declarative context characters."
    )


def _open_or_create(path: str, schema: Schema):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        return whoosh.index.create_in(path, schema)
    if whoosh.index.exists_in(path):
        return whoosh.index.open_dir(path)
    return whoosh.index.create_in(path, schema)


class WikiMemAgent(BaseAgent):
    def __init__(self, config: WikiMemAgentConfig = WikiMemAgentConfig()):
        self.config = config
        base = config.memory_cache_dir
        self._decl_path = os.path.join(base, "declarative")
        self._page_path = os.path.join(base, "pages")
        schema_factory = lambda: Schema(
            doc_id=ID(stored=True, unique=True),
            content=TEXT(stored=True),
        )
        self._decl_index = _open_or_create(self._decl_path, schema_factory())
        self._page_index = _open_or_create(self._page_path, schema_factory())
        self.llm = LlmFactory.create(
            provider_name=config.llm_provider, config=config.llm_config
        )

    # ------------------------------------------------------------------ #
    # Declarative store (corpus / episodic facts) — used by LoCoMo/DialSim
    # ------------------------------------------------------------------ #
    def _count(self, index) -> int:
        with index.searcher() as s:
            return s.doc_count_all()

    def add_memory(self, content: str, doc_id=None):
        if doc_id is None:
            doc_id = f"decl_{self._count(self._decl_index)}"
        writer = self._decl_index.writer()
        writer.update_document(doc_id=doc_id, content=content)
        writer.commit()

    def delete_memory(self, doc_id):
        writer = self._decl_index.writer()
        writer.delete_by_term("doc_id", doc_id)
        writer.commit()

    # ------------------------------------------------------------------ #
    # Lesson pages (the generative / procedural channel)
    # ------------------------------------------------------------------ #
    def _render_dialog(self, messages: List[Dict[str, str]]) -> str:
        return "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
        )

    def _route(self, text: str) -> tuple:
        """Return (page_id, current_content) for the nearest page, or a new id."""
        if self._count(self._page_index) > 0 and text.strip():
            with self._page_index.searcher() as searcher:
                q = QueryParser("content", self._page_index.schema, group=OrGroup).parse(text)
                hits = searcher.search(q, limit=1)
                if len(hits) > 0 and hits[0].score >= self.config.route_threshold:
                    return hits[0]["doc_id"], hits[0]["content"]
        return f"page_{self._count(self._page_index)}", None

    def _consolidate(self, current: Optional[str], dialog: str) -> Optional[str]:
        """Rewrite a page integrating the new dialog. None if the rewrite is empty."""
        try:
            page = self.llm.generate_response(
                messages=[
                    {"role": "system", "content": _CONSOLIDATE_SYSTEM},
                    {
                        "role": "user",
                        "content": f"CURRENT PAGE (may be empty):\n{current or '(none)'}\n\n"
                        f"NEW INTERACTION AND FEEDBACK:\n{dialog}",
                    },
                ]
            )
        except Exception as e:
            print(f"[WikiMem] consolidation failed ({e}); keeping prior page.")
            return None  # keep/revert: a failed rewrite does not change the page
        page = (page or "").strip()
        return page[: self.config.max_page_chars] if page else None

    def add_conversation_to_memory(
        self,
        messages: List[Dict[str, str]],
        conversation_idx: Union[int, str] = 0,
    ):
        """Consolidate a feedback dialog into a (bounded) lesson page."""
        dialog = self._render_dialog(messages)
        if self.config.consolidate:
            page_id, current = self._route(dialog)
            page = self._consolidate(current, dialog)
            if not page:  # frozen gate: empty rewrite -> keep/revert (no write)
                return
            content = page
        else:
            # Ablation: append the raw dialog as its own page (RAG-like).
            page_id, content = f"page_{conversation_idx}", dialog

        writer = self._page_index.writer()
        writer.update_document(doc_id=page_id, content=content)  # replace, don't append
        writer.commit()

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def _search(self, index, query_text: str, k: int) -> List[str]:
        if not query_text.strip() or self._count(index) == 0:
            return []
        with index.searcher() as searcher:
            q = QueryParser("content", index.schema, group=OrGroup).parse(query_text)
            hits = searcher.search(q, limit=k)
            return [h["content"] for h in hits]

    # ------------------------------------------------------------------ #
    # Generation — reconstruct the answer from consolidated pages
    # ------------------------------------------------------------------ #
    def generate_response(
        self,
        messages: List[Dict[str, str]],
        lang: Literal["en", "zh"] = "en",
        retrieve_k: int = None,
    ) -> str:
        retrieve_k = retrieve_k if retrieve_k is not None else self.config.retrieve_k
        question = messages[-1]["content"]

        pages = self._search(self._page_index, question, self.config.lesson_k)
        decl = self._search(self._decl_index, question, retrieve_k)

        context, used = [], 0
        for chunk in decl:
            if used + len(chunk) > self.config.max_context_chars:
                break
            context.append(chunk)
            used += len(chunk)
        context_block = "\n".join(context)
        pages_block = "\n\n".join(pages)

        self.set_last_memory_trace(
            [{"kind": "lesson_page", "content": p} for p in pages]
            + [{"kind": "declarative", "content": c} for c in context]
        )

        if lang == "zh":
            user_prompt = "".join(
                [
                    (f"相关知识：\n{context_block}\n\n" if context_block else ""),
                    (
                        f"从过往反馈整合而成的经验页（请据此改进回答）：\n{pages_block}\n\n"
                        if pages_block
                        else ""
                    ),
                    f"用户输入：\n{question}\n\n请准确、自然地回答用户的输入。",
                ]
            )
        else:
            user_prompt = "".join(
                [
                    (f"Context:\n{context_block}\n\n" if context_block else ""),
                    (
                        "Consolidated lessons from past feedback (apply them to improve "
                        f"your answer):\n{pages_block}\n\n"
                        if pages_block
                        else ""
                    ),
                    f"User:\n{question}\n\nRespond naturally and appropriately to the user's input above.",
                ]
            )

        messages[-1]["content"] = user_prompt
        return self.llm.generate_response(messages=messages)

    # ------------------------------------------------------------------ #
    # Persistence / artifacts
    # ------------------------------------------------------------------ #
    def save_memories(self):
        # Whoosh commits on write; nothing extra to persist.
        pass

    def load_memories(self):
        self._decl_index = whoosh.index.open_dir(self._decl_path)
        self._page_index = whoosh.index.open_dir(self._page_path)

    def export_memory_records(self) -> List[Dict[str, str]]:
        records = []
        with self._page_index.searcher() as searcher:
            for doc in searcher.documents():
                records.append(
                    {"id": doc.get("doc_id"), "page": doc.get("content", "")}
                )
        return records
