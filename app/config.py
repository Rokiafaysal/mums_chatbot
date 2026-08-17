import os
import gc
import logging

import cohere
from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("mums_app")

COHERE_API_KEY = os.environ.get("COHERE_API_KEY")

QDRANT_PATH = os.environ.get("QDRANT_PATH", "/data/my_qdrant_data")
DOCSTORE_PATH = os.environ.get("DOCSTORE_PATH", "/data/docstore.json")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "chatbot_ar")

EMBED_MODEL_NAME = os.environ.get(
    "EMBED_MODEL_NAME",
    "intfloat/multilingual-e5-large"
)

WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "medium")
VOICE = os.environ.get("TTS_VOICE", "ar-EG-SalmaNeural")

if not COHERE_API_KEY:
    log.warning("COHERE_API_KEY is not set — LLM calls will fail.")


# ─────────────────────────────
# COHERE (LAZY INIT FIX)
# ─────────────────────────────

_co = None

def get_cohere():
    """
    Create Cohere client only when needed (avoids crash on startup)
    """
    global _co

    if _co is None:
        api_key = os.environ.get("COHERE_API_KEY")

        if not api_key:
            raise ValueError("COHERE_API_KEY is missing in environment variables")

        _co = cohere.ClientV2(api_key=api_key)

    return _co


# ─────────────────────────────
# EMBEDDINGS
# ─────────────────────────────

log.info("Loading embedding model: %s", EMBED_MODEL_NAME)
embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)


# ─────────────────────────────
# QDRANT SETUP
# ─────────────────────────────

log.info("Opening Qdrant store at: %s", QDRANT_PATH)

qdrant_client = QdrantClient(
    path=QDRANT_PATH,
    prefer_grpc=False
)

vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name=QDRANT_COLLECTION
)

index = VectorStoreIndex.from_vector_store(
    vector_store,
    embed_model=embed_model
)

retriever = VectorIndexRetriever(
    index=index,
    similarity_top_k=3,
    embed_model=embed_model
)

gc.collect()

log.info("Qdrant retriever ready.")