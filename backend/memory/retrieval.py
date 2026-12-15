"""Context-aware long-term memory retrieval for the AI conversation engine."""

from typing import Any

from memory.long_term_memory import LongTermMemory


class MemoryRetriever:
    """Selects relevant consented memories to ground AI responses."""

    def __init__(self, long_term_memory: LongTermMemory) -> None:
        self._ltm = long_term_memory

    async def retrieve_for_query(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """Retrieve relevant long-term memories matching the user's message."""
        if not query.strip():
            return []
        return await self._ltm.search_memories(query, limit=limit)

    @staticmethod
    def format_for_prompt(memories: list[dict[str, Any]]) -> str:
        """Format retrieved memories into a concise system context block."""
        if not memories:
            return ""
        lines = ["Relevant user-approved long-term memories (use only when relevant to the query):"]
        for mem in memories:
            lines.append(f"- [{mem['category']}] {mem['content']}")
        return "\n".join(lines)
