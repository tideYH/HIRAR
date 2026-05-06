import logging
import numpy as np

logger = logging.getLogger(__name__)


class FineGrainedFeedback:

    PROMPT_TEMPLATE = """Input:
An image, a set of basic semantics [{semantics_str}].
Direction:
1. Expert in matching texts to pictures, skilled at understanding visual content and verifying whether an image accurately reflects the meaning of a textual query.
2. Examine the image: Carefully analyze the image and ensure that you fully understand all visible details, including objects, actions, colors, and context, to form a complete mental picture.
3. Assess all semantics: For basic semantics in the set, evaluate whether the image accurately reflects or depicts the described element, checking the presence and relevance.
4. Evaluate for full compliance: Determine whether the image fully complies with each semantic in the set, ensuring that there are no discrepancies or missing elements between the image and the described semantics.
5. Judge the results: Based on the evaluations, assign a value for each semantic in the set to indicate whether it matches the image.
6. Output a sequence of 0/1 values separated by a comma indicating whether the basic semantic is correct, where 1 means the semantic matches the image and 0 means it does not."""

    def __init__(self, committee):
        self.committee = committee

    def evaluate(self, basic_semantics: list, image_path: str) -> float:
        J = len(basic_semantics)
        semantics_str = ", ".join(basic_semantics)
        prompt = self.PROMPT_TEMPLATE.format(semantics_str=semantics_str)

        all_votes = []
        for model in self.committee.models:
            try:
                response = model.generate_multimodal(prompt, image_path)
                seq = self._parse_response(response, J)
                if seq is not None:
                    all_votes.append(seq)
            except Exception as e:
                logger.warning(f"Fine feedback error ({model.model_name}): {e}")

        if not all_votes:
            return 0.0

        consensus = self.committee.position_wise_majority_vote(all_votes)
        a_m = np.mean(consensus)
        return float(a_m)

    def _parse_response(self, response: str, expected_length: int):
        import re
        numbers = re.findall(r'[01]', response)
        if len(numbers) >= expected_length:
            seq = [int(x) for x in numbers[:expected_length]]
            return seq

        try:
            parts = response.replace(' ', '').split(',')
            seq = [int(x) for x in parts if x in ('0', '1')]
            if len(seq) == expected_length:
                return seq
        except (ValueError, TypeError):
            pass

        return None
