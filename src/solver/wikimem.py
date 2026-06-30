"""Solver for the WikiMem generative-memory baseline.

Mirrors the SkillMem/BM25 lifecycle: corpus turns go into the agent's
*declarative* index, while feedback dialogs are consolidated into evolving
*lesson pages* by `add_conversation_to_memory`.
"""
from typing import Dict, List

from tqdm import tqdm

from src.agent.wikimem import WikiMemAgent, WikiMemAgentConfig
from src.solver.base import BaseSolver


class WikiMemSolver(BaseSolver):
    AGENT_CLASS = WikiMemAgent

    def __init__(self, config: WikiMemAgentConfig, memory_cache_dir):
        super().__init__(config, memory_cache_dir)
        self.method_name = "WikiMem"
        self.current_conversation_memory_ids = []

    def create_or_load_memory(self, dialogs: List[Dict]):
        # Consolidation issues one LLM call per feedback dialog; keep it
        # single-threaded so the Whoosh writer stays consistent (matches the
        # BM25 / SkillMem baselines).
        return self._create_or_load_memory(dialogs, can_thread=False)

    # --- Corpus loading (LoCoMo / DialSim) -> declarative index ----------- #
    def memory_locomo_conversation(self, conversation, session_cnt: int):
        pbar = tqdm(
            total=session_cnt,
            desc="Adding corpus to declarative memory",
            ascii=True,
            dynamic_ncols=False,
            ncols=80,
        )
        session_idx = 1
        while f"session_{session_idx}" in conversation:
            session_date_time = conversation[f"session_{session_idx}_date_time"]
            session = conversation[f"session_{session_idx}"]
            for turn in session:
                turn_date_time = session_date_time + " Turn " + turn["dia_id"].split(":")[1]
                content = turn_date_time + "\n" + "Speaker " + turn["speaker"] + " says : " + turn["text"]
                self.agent.add_memory(content=content, doc_id=turn_date_time)
                self.current_conversation_memory_ids.append(turn_date_time)
            session_idx += 1
            pbar.update(1)
        pbar.close()

    def memory_dialsim_conversation(self, conversation, session_cnt: int):
        return self.memory_locomo_conversation(conversation, session_cnt)

    def delete_conversation_memory(self):
        for memory_id in self.current_conversation_memory_ids:
            self.agent.delete_memory(memory_id)
        self.current_conversation_memory_ids = []


# Re-exported so the registry can reference `src.solver.wikimem.WikiMemAgentConfig`
# (same pattern as the BM25 / SkillMem baselines).
__all__ = ["WikiMemSolver", "WikiMemAgentConfig"]
