import os
import time
import base64
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseMLLMWrapper(ABC):

    def __init__(self, model_name: str, provider: str,
                 temperature: float = 0.0, max_tokens: int = 512,
                 retry_attempts: int = 3, retry_delay: float = 1.0,
                 timeout: int = 30):
        self.model_name = model_name
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retry_attempts = retry_attempts
        self.retry_delay = retry_delay
        self.timeout = timeout

    def encode_image_base64(self, image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def _retry_call(self, func, *args, **kwargs):
        for attempt in range(self.retry_attempts):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.warning(
                    f"[{self.model_name}] Attempt {attempt+1}/{self.retry_attempts} "
                    f"failed: {e}"
                )
                if attempt < self.retry_attempts - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
        logger.error(f"[{self.model_name}] All retry attempts exhausted.")
        return None

    @abstractmethod
    def generate_text(self, prompt: str) -> str:
        pass

    @abstractmethod
    def generate_multimodal(self, prompt: str, image_path: str) -> str:
        pass


class GPTWrapper(BaseMLLMWrapper):

    def __init__(self, model_id: str = "gpt-4o", **kwargs):
        super().__init__(provider="openai", **kwargs)
        self.model_id = model_id
        from openai import OpenAI
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            timeout=self.timeout
        )

    def generate_text(self, prompt: str) -> str:
        def _call():
            response = self.client.chat.completions.create(
                model=self.model_id,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content.strip()
        result = self._retry_call(_call)
        return result or ""

    def generate_multimodal(self, prompt: str, image_path: str) -> str:
        def _call():
            b64_img = self.encode_image_base64(image_path)
            response = self.client.chat.completions.create(
                model=self.model_id,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_img}"
                        }}
                    ]
                }]
            )
            return response.choices[0].message.content.strip()
        result = self._retry_call(_call)
        return result or ""


class GeminiWrapper(BaseMLLMWrapper):

    def __init__(self, model_id: str = "gemini-1.5-pro", **kwargs):
        super().__init__(provider="google", **kwargs)
        self.model_id = model_id
        import google.generativeai as genai
        genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
        self.model = genai.GenerativeModel(
            self.model_id,
            generation_config={
                "temperature": self.temperature,
                "max_output_tokens": self.max_tokens
            }
        )

    def generate_text(self, prompt: str) -> str:
        def _call():
            response = self.model.generate_content(prompt)
            return response.text.strip()
        result = self._retry_call(_call)
        return result or ""

    def generate_multimodal(self, prompt: str, image_path: str) -> str:
        def _call():
            from PIL import Image
            img = Image.open(image_path)
            response = self.model.generate_content([prompt, img])
            return response.text.strip()
        result = self._retry_call(_call)
        return result or ""


class QwenWrapper(BaseMLLMWrapper):

    def __init__(self, model_id: str = "qwen-vl-max", **kwargs):
        super().__init__(provider="dashscope", **kwargs)
        self.model_id = model_id
        import dashscope
        dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY")

    def generate_text(self, prompt: str) -> str:
        def _call():
            import dashscope
            response = dashscope.Generation.call(
                model='qwen-max',
                prompt=prompt,
                temperature=self.temperature
            )
            return response.output.text.strip()
        result = self._retry_call(_call)
        return result or ""

    def generate_multimodal(self, prompt: str, image_path: str) -> str:
        def _call():
            import dashscope
            abs_path = f"file://{os.path.abspath(image_path)}"
            messages = [{
                "role": "user",
                "content": [
                    {"image": abs_path},
                    {"text": prompt}
                ]
            }]
            response = dashscope.MultiModalConversation.call(
                model=self.model_id,
                messages=messages,
                temperature=self.temperature
            )
            return response.output.choices[0].message.content[0]['text'].strip()
        result = self._retry_call(_call)
        return result or ""


class MLLMCommittee:

    PROVIDER_MAP = {
        'openai': GPTWrapper,
        'google': GeminiWrapper,
        'dashscope': QwenWrapper
    }

    def __init__(self, config: dict):
        self.config = config
        self.threshold = config.get('majority_vote_threshold', 2)
        retry_attempts = config.get('retry_attempts', 3)
        retry_delay = config.get('retry_delay', 1.0)
        timeout = config.get('timeout', 30)

        self.models = []
        for model_cfg in config['committee']:
            provider = model_cfg['provider']
            wrapper_cls = self.PROVIDER_MAP.get(provider)
            if wrapper_cls is None:
                logger.error(f"Unknown provider: {provider}")
                continue
            model = wrapper_cls(
                model_id=model_cfg['model_id'],
                model_name=model_cfg['name'],
                temperature=model_cfg.get('temperature', 0.0),
                max_tokens=model_cfg.get('max_tokens', 512),
                retry_attempts=retry_attempts,
                retry_delay=retry_delay,
                timeout=timeout
            )
            self.models.append(model)

        master_cfg = next(
            (m for m in config['committee'] if m['name'].lower().startswith('gpt')),
            config['committee'][0]
        )
        master_provider = master_cfg['provider']
        master_cls = self.PROVIDER_MAP[master_provider]
        self.master_model = master_cls(
            model_id=master_cfg['model_id'],
            model_name=master_cfg['name'],
            temperature=master_cfg.get('temperature', 0.0),
            max_tokens=master_cfg.get('max_tokens', 512),
            retry_attempts=retry_attempts,
            retry_delay=retry_delay,
            timeout=timeout
        )

    def majority_vote(self, votes: list) -> int:
        return 1 if sum(votes) >= self.threshold else 0

    def position_wise_majority_vote(self, vote_matrix: list) -> list:
        import numpy as np
        if not vote_matrix:
            return []
        arr = np.array(vote_matrix)
        consensus = (np.sum(arr, axis=0) >= self.threshold).astype(int)
        return consensus.tolist()
