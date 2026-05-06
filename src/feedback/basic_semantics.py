import ast
import logging

logger = logging.getLogger(__name__)


class BasicSemanticsParser:

    PROMPT_TEMPLATE = """Input:
A query ({query}).
Direction:
1. Expert in sentence structure analysis. Capable of breaking down complex queries into simple, interpretable basic semantics.
2. Separate ({query}) into basic semantics using syntactic analysis.
3. Understand the sentence: Carefully read and interpret the query.
4. Analyze sentence structure: Use syntactic parsing to understand grammatical relationships such as subject-verb-object structure, prepositional phrases, and adverbial clauses.
5. Segment into basic semantics: Break down the query into minimal semantic units that each convey a single, understandable concept.
6. Verify completeness and clarity: Ensure that each basic semantic is meaningful on its own and captures the intent of the original sentence.
7. Output the basic semantics. Only output in array format without any additional content.
Example:
The result of 'a man is running on the playground' should be ['a man', 'is running', 'on the playground']."""

    def __init__(self, master_model):
        self.master_model = master_model

    def parse(self, query: str) -> list:
        prompt = self.PROMPT_TEMPLATE.format(query=query)
        response = self.master_model.generate_text(prompt)

        if not response:
            logger.warning(f"Empty response for query '{query}'. Using fallback.")
            return self._fallback_parse(query)

        try:
            result = ast.literal_eval(response)
            if isinstance(result, list) and len(result) >= 2:
                return result
        except (ValueError, SyntaxError) as e:
            logger.warning(f"Failed to parse MLLM response: '{response}'. Error: {e}")

        try:
            import json
            result = json.loads(response)
            if isinstance(result, list) and len(result) >= 2:
                return result
        except (json.JSONDecodeError, TypeError):
            pass

        return self._fallback_parse(query)

    def _fallback_parse(self, query: str) -> list:
        import re
        prepositions = r'\b(in|on|at|with|by|for|from|to|into|onto|upon|near|beside|behind|between|among|under|over|above|below|through|across|along|around|during|before|after|until|while)\b'
        parts = re.split(f'(?={prepositions})', query, flags=re.IGNORECASE)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) < 2:
            words = query.split()
            mid = len(words) // 2
            parts = [' '.join(words[:mid]), ' '.join(words[mid:])]
        return parts
