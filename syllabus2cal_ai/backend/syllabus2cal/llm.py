from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional
import os, json, requests

@dataclass
class LLMConfig:
    mode: str = "mock"  # "mock" or "openai_compatible"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None

    @staticmethod
    def from_env() -> "LLMConfig":
        return LLMConfig(
            mode=os.getenv("LLM_MODE", "mock").strip(),
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
            model=os.getenv("LLM_MODEL"),
        )

class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def chat_json(self, system: str, user: str, json_schema: Dict[str, Any]) -> Dict[str, Any]:
        if self.cfg.mode == "mock":
            return {"events": []}

        if self.cfg.mode == "openai_compatible":
            return self._openai_compatible(system, user)

        raise ValueError(f"Unknown LLM_MODE: {self.cfg.mode}")

    def _openai_compatible(self, system: str, user: str) -> Dict[str, Any]:
        if not (self.cfg.api_key and self.cfg.base_url and self.cfg.model):
            raise ValueError("LLM_MODE=openai_compatible requires LLM_API_KEY, LLM_BASE_URL, LLM_MODEL")

        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.cfg.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.cfg.model,
            "messages": [{"role":"system","content":system},{"role":"user","content":user}],
            "temperature": 0.2
        }
        r = requests.post(url, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)
