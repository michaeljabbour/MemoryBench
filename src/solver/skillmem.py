"""Solver for the SkillMem procedural-memory baseline.

Mirrors the BM25 solver's lifecycle but routes corpus turns into the agent's
*declarative* index while feedback dialogs are distilled into the *procedural*
(skill) index by `add_conversation_to_memory`.
"""
from tqdm import tqdm
from typing import List, Dict

from src.agent.skillmem import SkillMemAgent, SkillMemAgentConfig
from src.solver.base import BaseSolver


class SkillMemSolver(BaseSolver):
    AGENT_CLASS = SkillMemAgent

    def __init__(self, config: SkillMemAgentConfig, memory_cache_dir):
        super().__init__(config, memory_cache_dir)
        self.method_name = "SkillMem"
        self.current_conversation_memory_ids = []

    def create_or_load_memory(self, dialogs: List[Dict]):
        # Distillation issues one LLM call per dialog; keep it single-threaded so
        # the Whoosh writer stays consistent (matches the BM25 baseline).
        return self._create_or_load_memory(dialogs, can_thread=False)

    # --- Corpus loading (LoCoMo / DialSim) → declarative index ------------- #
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

    def memory_dialsim_conversation(self, conversation, session_cnt: int):
        return self.memory_locomo_conversation(conversation, session_cnt)

    def delete_conversation_memory(self):
        for memory_id in self.current_conversation_memory_ids:
            self.agent.delete_memory(memory_id)
        self.current_conversation_memory_ids = []


# `SkillMemAgentConfig` is imported above so the registry can reference it as
# `src.solver.skillmem.SkillMemAgentConfig` (same pattern as the BM25 baseline).
__all__ = ["SkillMemSolver", "SkillMemAgentConfig"]
