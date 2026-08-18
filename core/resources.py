import os
import spacy
import logging
from transformers import pipeline
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger("resources")

class Resources:
    """
    Global Resource Manager to prevent redundant loading of heavy models
    and ensure thread-safe singletons for database clients.
    """
    _embeddings = None
    _nlp = None
    _bert_ner = None
    _kb = None

    @classmethod
    def get_embeddings(cls):
        if cls._embeddings is None:
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
            print("[Resources] Loading Similarity Model (all-MiniLM-L6-v2)...")
            cls._embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={"local_files_only": True},
            )
        return cls._embeddings

    @classmethod
    def get_bert(cls):
        """HuggingFace BERT NER singleton."""
        if cls._bert_ner is None:
            print("[Resources] Loading BERT NER Model (dslim/bert-base-NER)...")
            try:
                # aggregation_strategy="simple" handles multi-token words automatically
                cls._bert_ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
                print("[Resources] BERT NER Loaded.")
            except Exception as e:
                logger.error(f"BERT NER failed to load: {e}")
                cls._bert_ner = None
        return cls._bert_ner

    @classmethod
    def get_nlp(cls):
        if cls._nlp is None:
            print("[Resources] Loading NLP Model (en_core_web_sm)...")
            try:
                cls._nlp = spacy.load("en_core_web_sm")
            except Exception:
                import subprocess
                subprocess.call(["python", "-m", "spacy", "download", "en_core_web_sm"])
                cls._nlp = spacy.load("en_core_web_sm")
        return cls._nlp

    @classmethod
    def get_kb(cls):
        """Unified Knowledge Base singleton to avoid multi-client state issues on Win."""
        if cls._kb is None:
            from core.rag import TalentKnowledgeBase
            print("[Resources] Initializing Talent Knowledge Base (ChromaDB)...")
            cls._kb = TalentKnowledgeBase()
            # EAGER LOAD ChromaDB in main thread to avoid threading crashes later
            _ = cls._kb.vector_db
        return cls._kb

    @classmethod
    def preload_all(cls):
        """Sequential eager load for high stability."""
        cls.get_nlp()
        cls.get_bert()
        cls.get_embeddings()
        cls.get_kb()
        print("[Resources] All heavy resources pre-loaded.")
