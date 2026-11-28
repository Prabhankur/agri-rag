"""Deterministic test doubles. They implement the same abstractions as production components
(Liskov substitution), which is what lets the whole pipeline run in CI without models or keys."""

from __future__ import annotations

import hashlib
import re
from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from app.core.config import ProviderConfig
from app.embeddings.base import EmbeddingProvider, l2_normalize
from app.llm.base import LLMProvider, LLMRequest, LLMResponse
from app.retrieval.reranking.base import RelevanceScorer

_WORD = re.compile(r"[a-z0-9ऀ-ॿ]+")


class HashingEmbedder(EmbeddingProvider):
    """Bag-of-words feature hashing: texts sharing words get similar vectors."""

    def __init__(self, dim: int = 64, name: str = "test-hashing-embedder") -> None:
        self._dim = dim
        self._name = name
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def dimension(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for w in _WORD.findall(text.lower()):
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self._dim] += 1.0 if (h >> 8) & 1 else -1.0
        if not v.any():
            v[0] = 1.0
        return v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vec(text)[None, :])[0]


class OverlapScorer(RelevanceScorer):
    """Relevance = share of query words present in the passage."""

    name = "overlap"

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(_WORD.findall(query.lower()))
        out = []
        for p in passages:
            w = set(_WORD.findall(p.lower()))
            out.append(len(q & w) / len(q) if q else 0.0)
        return out


def provider_config(name: str = "fake", priority: int = 1, **kw) -> ProviderConfig:
    base = dict(
        name=name, adapter="openai_compatible", model=f"{name}-model", api_key_env="X",
        priority=priority, max_retries=1, context_window=100_000, max_output_tokens=4096,
        input_price_per_million=1.0, output_price_per_million=2.0,
    )
    base.update(kw)
    return ProviderConfig(**base)


class ScriptedProvider(LLMProvider):
    """Returns queued strings or raises queued exceptions, recording every request."""

    def __init__(self, config: ProviderConfig, script: list[str | Exception | Callable] | None = None,
                 default: str | Callable | None = None) -> None:
        super().__init__(config)
        self.script: deque = deque(script or [])
        self.default = default
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        item = self.script.popleft() if self.script else self.default
        if item is None:
            raise AssertionError(f"{self.name}: no scripted response left")
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(request)
        return LLMResponse(text=item, provider=self.name, model=self.config.model,
                           input_tokens=100, output_tokens=50, latency_ms=5)


_SOURCE_RE = re.compile(r'<source id="(S\d+)"[^>]*>\n(.*?)\n</source>', re.DOTALL)


def grounded_answer_from_prompt(must_contain: str, claim: str, ptype: str = "recommendation") -> Callable:
    """Build an LLM stand-in that cites whichever source contains ``must_contain``."""

    def respond(request: LLMRequest) -> str:
        import json

        prompt = request.messages[-1].content
        sources = dict(_SOURCE_RE.findall(prompt))
        sid = next((k for k, v in sources.items() if must_contain in v), None)
        if sid is None:
            return json.dumps({"status": "insufficient_evidence", "summary": "", "points": [],
                               "missing_information": ["not in sources"]})
        return json.dumps({
            "status": "answered",
            "summary": f"{claim} [{sid}]",
            "points": [{"text": claim, "citations": [sid], "type": ptype}],
            "applicability": {"crops": ["rice"], "regions": [], "seasons": []},
            "missing_information": [], "follow_up_question": None,
        })

    return respond
