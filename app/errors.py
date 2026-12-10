class ServiceError(Exception):
    """Raised when an external provider (embeddings, vector DB, reranker, LLM) fails."""

    def __init__(self, provider: str, message: str, status_code: int = 502):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.message = message
        self.status_code = status_code
