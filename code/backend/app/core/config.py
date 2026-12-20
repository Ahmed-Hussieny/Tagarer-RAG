from pydantic import model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Database
    POSTGRES_USER: str = "tagarer"
    POSTGRES_PASSWORD: str = "changeme"
    POSTGRES_DB: str = "tagarer"
    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = 5432

    @property
    def DATABASE_URL(self) -> str:
        return f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    # Auth — stateless JWT verification only. Tokens are issued by the main
    # Tagarer app; both sides share this secret (HS256).
    JWT_SECRET_KEY: str = "changeme-rotate-in-production"
    JWT_ALGORITHM: str = "HS256"

    # Redis
    REDIS_HOST: str = "redis"
    REDIS_PORT: int = 6379

    @property
    def REDIS_URL(self) -> str:
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}"

    # Backend
    # Fail closed: a forgotten env var must not enable dev-only behaviour.
    # Dev compose / .env set ENVIRONMENT=development explicitly.
    ENVIRONMENT: str = "production"
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "console"
    CORS_ORIGINS: str = "http://localhost:3000"
    # Local load/stress runs set this false so per-IP limits don't dominate the
    # measurement. Must stay true everywhere else.
    RATE_LIMIT_ENABLED: bool = True

    # Storage
    S3_ENDPOINT: str = ""
    S3_REGION: str = "us-east-1"
    S3_ACCESS_KEY_ID: str = ""
    S3_SECRET_ACCESS_KEY: str = ""
    S3_BUCKET_NAME: str = "tagarer-documents"

    STORAGE_PROVIDER: str = "local"  # "local" or "s3"
    LOCAL_STORAGE_PATH: str = "/app/uploads"
    # Stripe
    STRIPE_SECRET_KEY: str = ""
    STRIPE_WEBHOOK_SECRET: str = ""
    STRIPE_PRICE_PER_CREDIT: float = 0.10  # $0.10 per credit
    STRIPE_SUCCESS_URL: str = "http://localhost:3000/wallet?success=true"
    STRIPE_CANCEL_URL: str = "http://localhost:3000/wallet?canceled=true"

    # Credit costs
    CREDIT_COST_PER_QUERY: float = 1.0  # credits per Q&A query
    CREDIT_COST_PER_SEARCH: float = 0.5  # credits per search
    CREDIT_COST_PER_CHAT: float = 1.0  # credits per chat turn
    CREDIT_COST_PER_TRANSCRIPTION: float = 1.0  # credits per voice transcription
    DAILY_QUERY_LIMIT: int = 100  # max Q&A queries per day (0 = unlimited)
    MONTHLY_SPEND_LIMIT: float = 0.0  # 0 = unlimited
    LOW_BALANCE_THRESHOLD: float = 10.0  # warn when balance below this

    # Sentry

    # LLM / Embeddings
    # AI provider: "ollama" = local-first (dev/testing, no API key);
    # "openai" = API-key provider for production (OpenAI or any
    # OpenAI-compatible endpoint: Azure OpenAI, Groq, OpenRouter, vLLM, ...).
    AI_PROVIDER: str = "ollama"
    OLLAMA_THINK: bool | None = None
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_LLM_MODEL: str = "qwen2.5:1.5b-instruct"
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_LLM_MODEL: str = "gpt-5.4-mini"
    OPENAI_REASONING_EFFORT: str = "medium"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # Embedding model + dimensions (must match the AI provider above).
    # Ollama default: nomic-embed-text (768 dims).
    # OpenAI default: text-embedding-3-small (1536 dims).
    EMBEDDING_MODEL: str = "nomic-embed-text"
    EMBEDDING_DIMENSIONS: int = 768

    # Model routing — empty falls back to the default model
    LLM_FAST_MODEL: str = ""  # e.g. a small model for short queries
    LLM_BIG_MODEL: str = ""  # e.g. a large model for complex queries
    # Max concurrent LLM generations; callers waiting longer get HTTP 503.
    LLM_MAX_CONCURRENCY: int = 4
    LLM_QUEUE_TIMEOUT_SECONDS: float = 30
    # Cosine similarity a cached query must reach to replay its answer.
    SEMANTIC_CACHE_THRESHOLD: float = 0.97

    SENTRY_DSN: str = ""

    model_config = {"env_file": ".env", "extra": "ignore"}

    @model_validator(mode="after")
    def _validate_trust_anchor(self) -> "Settings":
        """The shared JWT secret is this service's single trust anchor.

        Fail fast instead of silently verifying anything with a public default.
        Dev/test keep the placeholder so local stacks start without setup.
        """
        if self.JWT_ALGORITHM != "HS256":
            raise ValueError("JWT_ALGORITHM must be HS256 (shared-secret verification)")
        if self.ENVIRONMENT.lower() not in ("development", "test"):
            if len(self.JWT_SECRET_KEY) < 32 or self.JWT_SECRET_KEY == "changeme-rotate-in-production":
                raise ValueError(
                    "JWT_SECRET_KEY must be a strong (>=32 char) shared secret when ENVIRONMENT != development"
                )
            if self.POSTGRES_PASSWORD == "changeme":
                raise ValueError("POSTGRES_PASSWORD must be changed when ENVIRONMENT != development")
        return self


settings = Settings()
