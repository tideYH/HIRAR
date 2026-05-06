import logging

logger = logging.getLogger(__name__)


class CoarseGrainedFeedback:

    PROMPT_TEMPLATE = """Input:
An image with a query ({query}).
Direction:
1. Expert in matching texts to pictures, skilled at understanding visual content and verifying whether an image accurately reflects the meaning of a textual query.
2. Focus on all details: Carefully evaluate the image, and ensure that details such as objects, colors, shapes, and background is thoroughly examined.
3. Identify all features: Break down the query into key elements by listing the specific objects, actions, or characteristics mentioned in the text.
4. Detailed evaluation: If the image includes items not explicitly mentioned in the query, but still relevant, confirm whether all elements described in the query are also present.
5. Judge accuracy: If all the things described in the query are fully represented in the image without any discrepancies, determine the match.
6. Output with Yes or No only, without any other words, ensuring that the response is concise and strictly limited based on the evaluation."""

    def __init__(self, committee):
        self.committee = committee

    def evaluate(self, query: str, image_path: str) -> int:
        prompt = self.PROMPT_TEMPLATE.format(query=query)
        votes = []

        for model in self.committee.models:
            try:
                response = model.generate_multimodal(prompt, image_path)
                vote = 1 if 'yes' in response.lower() else 0
                votes.append(vote)
            except Exception as e:
                logger.warning(f"Coarse feedback error ({model.model_name}): {e}")
                votes.append(0)

        return self.committee.majority_vote(votes)
