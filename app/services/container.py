"""Composition root: the ONLY place that knows concrete implementations.

Everything else depends on abstractions (EmbeddingProvider, RelevanceScorer, LLMProvider,
Chunker...). Tests and alternative deployments swap implementations by passing overrides here,
without touching business logic (Dependency Inversion).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from dotenv import load_dotenv

from app.core.config import Settings, load_llm_routing_config
from app.core.logging import get_logger
from app.core.security import ApiKeyAuthenticator, TokenBucketRateLimiter
from app.database.repositories import IngestionJobRepository, UsageRepository
from app.database.session import Database
from app.embeddings.base import EmbeddingProvider
from app.embeddings.providers.sentence_transformer import SentenceTransformerEmbedding
from app.embeddings.service import EmbeddingService
from app.generation.answer_generator import AnswerGenerator
from app.generation.context import ContextBuilder
from app.generation.query_understanding import QueryUnderstanding
from app.generation.safety import AnswerSafetyValidator
from app.ingestion.chunkers.hierarchical import HierarchicalChunker
from app.ingestion.chunkers.text_utils import HeuristicTokenCounter
from app.ingestion.cleaners.normalizer import TextNormalizer
from app.ingestion.cleaners.quality import DocumentQualityChecker
from app.ingestion.enrichment.classifier import RuleBasedDocumentClassifier
from app.ingestion.enrichment.enricher import MetadataEnricher
from app.ingestion.enrichment.lexicon import AgriLexicon
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.sources import SourceProfileRegistry
from app.ingestion.storage import RawDocumentStore
from app.llm.base import LLMProvider
from app.llm.factory import build_providers
from app.llm.router import LLMRouter
from app.llm.token_manager import TokenManager
from app.retrieval.index_manager import IndexManager
from app.retrieval.pipeline import HybridRetriever
from app.retrieval.reranking.base import FusedScoreFallback, RelevanceScorer
from app.retrieval.reranking.cross_encoder import CrossEncoderScorer
from app.retrieval.reranking.llm_reranker import LLMRelevanceScorer
from app.retrieval.reranking.reranker import CompositeReranker
from app.retrieval.sparse.tokenizer import AgriTokenizer
from app.services.evidence import EvidenceLoader
from app.services.ingestion_service import IngestionService
from app.services.query_service import QueryService

log = get_logger(__name__)


@dataclass
class Container:
    settings: Settings
    db: Database
    lexicon: AgriLexicon
    embedder: EmbeddingProvider
    index_manager: IndexManager
    router: LLMRouter
    token_manager: TokenManager
    query_service: QueryService
    ingestion_service: IngestionService
    embedding_service: EmbeddingService
    authenticator: ApiKeyAuthenticator
    rate_limiter: TokenBucketRateLimiter

    async def startup(self, *, recover_index: bool = True) -> None:
        async with self.db.session() as s:
            stale = await IngestionJobRepository(s).fail_stale_running()
            if stale:
                log.warning("stale_ingestion_jobs_failed", count=stale)
            usage = UsageRepository(s)
            now = datetime.now(UTC)
            day = now.replace(hour=0, minute=0, second=0, microsecond=0)
            self.token_manager.seed(
                daily_cost=await usage.cost_since(day),
                monthly_cost=await usage.cost_since(day.replace(day=1)),
                daily_tokens=await usage.tokens_by_provider_since(day),
            )
        if recover_index:
            await self.index_manager.initialize()

    async def shutdown(self) -> None:
        await self.ingestion_service.shutdown()
        await self.router.aclose()
        await self.db.dispose()


def build_container(
    settings: Settings,
    *,
    embedder: EmbeddingProvider | None = None,
    relevance_scorer: RelevanceScorer | None = None,
    llm_providers: list[LLMProvider] | None = None,
    db: Database | None = None,
) -> Container:
    load_dotenv(override=False)  # provider API keys are read from the environment
    settings.assert_production_safe()
    db = db or Database(settings.database)
    lexicon = AgriLexicon.load(settings.paths.lexicon_file)
    token_counter = HeuristicTokenCounter()
    normalizer = TextNormalizer()

    async def usage_sink(row: dict) -> None:
        async with db.session() as s:
            await UsageRepository(s).add(**row)

    routing = load_llm_routing_config(settings.paths.llm_providers_file)
    token_manager = TokenManager(settings.budget, usage_sink=usage_sink)
    providers = llm_providers if llm_providers is not None else build_providers(routing)
    router = LLMRouter(providers, routing, token_manager)
    if not providers:
        log.warning("no_llm_providers", detail="answers will fall back to sources-only")

    embedder = embedder or SentenceTransformerEmbedding(settings.embedding)
    tokenizer = AgriTokenizer()
    index_manager = IndexManager(db, settings, tokenizer)

    if relevance_scorer is None:
        relevance_scorer = {
            "cross_encoder": lambda: CrossEncoderScorer(settings.reranker),
            "llm": lambda: LLMRelevanceScorer(router),
            "none": FusedScoreFallback,
        }[settings.reranker.provider]()

    pipeline = IngestionPipeline(
        db=db,
        settings=settings,
        normalizer=normalizer,
        quality=DocumentQualityChecker(settings.ingestion),
        enricher=MetadataEnricher(lexicon, RuleBasedDocumentClassifier()),
        chunker=HierarchicalChunker(settings.chunking, token_counter, lexicon),
        store=RawDocumentStore(settings.paths.data_dir / "store"),
        profiles=SourceProfileRegistry(),
    )
    embedding_service = EmbeddingService(db, embedder, batch_size=max(settings.embedding.batch_size * 4, 16))
    ingestion_service = IngestionService(
        db=db, settings=settings, pipeline=pipeline, embeddings=embedding_service,
        index_manager=index_manager,
    )
    query_service = QueryService(
        settings=settings,
        db=db,
        understanding=QueryUnderstanding(lexicon, router, settings.generation),
        retriever=HybridRetriever(index_manager, embedder, settings.retrieval),
        evidence_loader=EvidenceLoader(db),
        reranker=CompositeReranker(settings.reranker, relevance_scorer),
        generator=AnswerGenerator(
            router,
            ContextBuilder(token_counter, settings.generation.parent_context_max_tokens),
            AnswerSafetyValidator(lexicon),
            settings.generation,
        ),
        index_manager=index_manager,
    )
    return Container(
        settings=settings,
        db=db,
        lexicon=lexicon,
        embedder=embedder,
        index_manager=index_manager,
        router=router,
        token_manager=token_manager,
        query_service=query_service,
        ingestion_service=ingestion_service,
        embedding_service=embedding_service,
        authenticator=ApiKeyAuthenticator(db, settings.security.api_key_pepper.get_secret_value()),
        rate_limiter=TokenBucketRateLimiter(
            settings.security.rate_limit_per_minute, settings.security.rate_limit_burst
        ),
    )
