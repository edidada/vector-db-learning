"""vector-db-learning 示例代码包。"""

from .store import DEFAULT_COLLECTION, DEFAULT_DIM, DEFAULT_METRIC, DEFAULT_URI, DocumentStore

__all__ = [
    "DocumentStore",
    "DEFAULT_URI",
    "DEFAULT_COLLECTION",
    "DEFAULT_DIM",
    "DEFAULT_METRIC",
]