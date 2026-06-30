"""
SkillMem — a procedural-memory baseline for MemoryBench.

Motivation
----------
MemoryBench shows that SOTA memory systems (Mem0, A-Mem, MemoryOS) lose to naive
RAG because they treat *every* input as declarative memory and index raw dialogs.
The benchmark's real signal is *procedural*: the feedback logs say how the system
performed and how to do better next time.

SkillMem implements the design implied by the paper's analysis:

1. **Two separate stores.** A *declarative* index (corpus / episodic facts, used by
   LoCoMo/DialSim) and a *procedural* index of distilled "skills". The failure mode
   of the SOTA systems is collapsing these into one pipeline.
2. **Distil feedback into skills, not transcripts.** Each feedback dialog is
   compressed by the LLM into one short, generalizable directive keyed by a
   "trigger" describing when it applies. Storing distilled skills (instead of raw
   dialogs) is what differentiates this from the RAG baselines.
3. **Task-keyed retrieval.** At inference we retrieve skills by the query/task text
   and inject them as "lessons learned", plus content-relevant declarative chunks.
   Injection is token-bounded so latency stays flat as the feedback log grows.

Retrieval uses Whoosh BM25 (already a MemoryBench dependency) so the baseline is
self-contained: no extra services beyond the LLM that all baselines already use.
"""
import json
import os
from typing import List, Dict, Optional, Literal, Union

from pydantic import BaseModel, Field

import whoosh
import whoosh.index
from whoosh.fields import Schema, TEXT, ID
from whoosh.qparser import QueryParser, OrGroup

from src.llms import LlmFactory
from src.agent.base_agent import BaseAgent
from src.utils import extract_json


_DISTILL_SYSTEM = """You analyze one past interaction between an AI assistant and a user, \
together with the user's feedback, and extract a single concise, GENERALIZABLE lesson that \
would help the assistant do better on SIMILAR future tasks.

Return ONLY a JSON object:
{"trigger": "<short description of the kind of task/situation this lesson applies to>",
 "lesson": "<one imperative directive: do X; avoid Y. Be specific and reusable, not tied to this exact question>"}

Rules:
- The lesson must transfer to other tasks of the same type, not restate this answer.
- Prefer lessons grounded in the user's feedback (what they liked/disliked).
- If the interaction contains no useful, transferable lesson, return {"trigger": "", "lesson": ""}.
"""


class SkillMemAgentConfig(BaseModel):
    llm_provider: Literal["openai", "vllm", "anthropic"] = Field(
        default="openai", description="The LLM provider to use for the agent."
    )
    llm_config: dict = Field(
        default_factory=dict, description="Configuration parameters for the LLM."
    )
    memory_cache_dir: str = Field(
        default="./skillmem_index",
        description="Directory holding the declarative and procedural indexes.",
    )
    retrieve_k: int = Field(
        default=5, description="Top declarative chunks to retrieve at inference."
    )
    skill_k: int = Field(
        default=5, description="Top procedural skills to retrieve at inference."
    )
    distill_skills: bool = Field(
        default=True,
        description="If True, compress each feedback dialog into a skill via the LLM. "
        "If False, fall back to storing the raw feedback (RAG-like, for ablation).",
    )
    dedup: bool = Field(
        default=False,
        description="Experimental: skip a new skill if a near-duplicate already exists "
        "(BM25 score above dedup_threshold).",
    )
    dedup_threshold: float = Field(
        default=8.0, description="BM25 score above which a skill is treated as a duplicate."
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


class SkillMemAgent(BaseAgent):
    def __init__(self, config: SkillMemAgentConfig = SkillMemAgentConfig()):
        self.config = config
        base = config.memory_cache_dir
        self._decl_path = os.path.join(base, "declarative")
        self._proc_path = os.path.join(base, "procedural")
        schema_factory = lambda: Schema(
            doc_id=ID(stored=True, unique=True),
            trigger=TEXT(stored=True),
            content=TEXT(stored=True),
        )
        self._decl_index = _open_or_create(self._decl_path, schema_factory())
        self._proc_index = _open_or_create(self._proc_path, schema_factory())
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
        writer.add_document(doc_id=doc_id, trigger="", content=content)
        writer.commit()

    def delete_memory(self, doc_id):
        writer = self._decl_index.writer()
        writer.delete_by_term("doc_id", doc_id)
        writer.commit()

    # ------------------------------------------------------------------ #
    # Procedural store (distilled skills) — built from feedback dialogs
    # ------------------------------------------------------------------ #
    def _render_dialog(self, messages: List[Dict[str, str]]) -> str:
        return "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
        )

    def _distill_skill(self, messages: List[Dict[str, str]]) -> Optional[Dict[str, str]]:
        """Compress one feedback dialog into {trigger, lesson}. None if no useful skill."""
        convo = self._render_dialog(messages)
        try:
            raw = self.llm.generate_response(
                messages=[
                    {"role": "system", "content": _DISTILL_SYSTEM},
                    {"role": "user", "content": f"Interaction and feedback:\n{convo}"},
                ]
            )
            obj = extract_json(raw)
            skill = json.loads(obj)
            lesson = (skill.get("lesson") or "").strip()
            trigger = (skill.get("trigger") or "").strip()
            if not lesson:
                return None
            return {"trigger": trigger, "lesson": lesson}
        except Exception as e:
            print(f"[SkillMem] distillation failed ({e}); falling back to raw feedback.")
            # Degraded mode: keep the user's last turn as a (weak) skill so no signal
            # is silently dropped during a long run.
            user_turns = [m["content"] for m in messages if m.get("role") == "user"]
            if not user_turns:
                return None
            return {"trigger": "", "lesson": user_turns[-1][: self.config.max_context_chars]}

    def _proc_duplicate(self, text: str) -> bool:
        if self._count(self._proc_index) == 0:
            return False
        with self._proc_index.searcher() as searcher:
            q = QueryParser("content", self._proc_index.schema, group=OrGroup).parse(text)
            hits = searcher.search(q, limit=1)
            return len(hits) > 0 and hits[0].score >= self.config.dedup_threshold

    def add_conversation_to_memory(
        self,
        messages: List[Dict[str, str]],
        conversation_idx: Union[int, str] = 0,
    ):
        """Distil a feedback dialog into a skill and store it in the procedural index."""
        conversation_idx = str(conversation_idx)
        if self.config.distill_skills:
            skill = self._distill_skill(messages)
            if skill is None:
                return
            trigger, lesson = skill["trigger"], skill["lesson"]
        else:
            # Ablation: store the raw dialog (RAG-like procedural channel).
            trigger, lesson = "", self._render_dialog(messages)

        searchable = f"{trigger}\n{lesson}".strip()
        if self.config.dedup and self._proc_duplicate(searchable):
            return
        writer = self._proc_index.writer()
        writer.add_document(
            doc_id=f"skill_{conversation_idx}",
            trigger=trigger,
            content=lesson,
        )
        writer.commit()

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def _search(self, index, query_text: str, k: int) -> List[Dict[str, str]]:
        if not query_text.strip() or self._count(index) == 0:
            return []
        with index.searcher() as searcher:
            q = QueryParser("content", index.schema, group=OrGroup).parse(query_text)
            hits = searcher.search(q, limit=k)
            return [{"trigger": h.get("trigger", ""), "content": h["content"]} for h in hits]

    def retrieve_skills(self, query: str, k: int) -> List[Dict[str, str]]:
        return self._search(self._proc_index, query, k)

    def retrieve_declarative(self, query: str, k: int) -> List[str]:
        return [h["content"] for h in self._search(self._decl_index, query, k)]

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def generate_response(
        self,
        messages: List[Dict[str, str]],
        lang: Literal["en", "zh"] = "en",
        retrieve_k: int = None,
    ) -> str:
        retrieve_k = retrieve_k if retrieve_k is not None else self.config.retrieve_k
        question = messages[-1]["content"]

        skills = self.retrieve_skills(question, self.config.skill_k)
        decl = self.retrieve_declarative(question, retrieve_k)

        # Token-bounded declarative context.
        context, used = [], 0
        for chunk in decl:
            if used + len(chunk) > self.config.max_context_chars:
                break
            context.append(chunk)
            used += len(chunk)
        context_block = "\n".join(context)

        skill_lines = []
        for s in skills:
            prefix = f"[{s['trigger']}] " if s["trigger"] else ""
            skill_lines.append(f"- {prefix}{s['content']}")
        skills_block = "\n".join(skill_lines)

        self.set_last_memory_trace(
            [{"kind": "skill", **s} for s in skills]
            + [{"kind": "declarative", "content": c} for c in context]
        )

        if lang == "zh":
            user_prompt = "".join(
                [
                    (f"相关知识：\n{context_block}\n\n" if context_block else ""),
                    (
                        f"过往用户反馈中总结的经验（请据此改进回答）：\n{skills_block}\n\n"
                        if skills_block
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
                        "Lessons learned from past user feedback (apply them to improve "
                        f"your answer):\n{skills_block}\n\n"
                        if skills_block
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
        self._proc_index = whoosh.index.open_dir(self._proc_path)

    def export_memory_records(self) -> List[Dict[str, str]]:
        records = []
        with self._proc_index.searcher() as searcher:
            for doc in searcher.documents():
                records.append(
                    {
                        "id": doc.get("doc_id"),
                        "trigger": doc.get("trigger", ""),
                        "lesson": doc.get("content", ""),
                    }
                )
        return records
