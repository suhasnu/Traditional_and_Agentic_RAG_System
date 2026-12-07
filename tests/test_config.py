from rag.config import load_config


def test_loads_project_config():
    config = load_config()
    assert config.chunking.chunk_overlap < config.chunking.chunk_size
    assert 0.0 <= config.retrieval.min_score <= 1.0
    assert config.llm.provider in {"anthropic", "groq", "google"}


def test_environment_override(monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "11")
    assert load_config().retrieval.top_k == 11


def test_missing_file_falls_back_to_defaults(tmp_path):
    config = load_config(tmp_path / "absent.yaml")
    assert config.embedding.model == "all-MiniLM-L6-v2"


def test_temperature_defaults_to_provider_default():
    assert load_config().llm.temperature is None


def test_temperature_can_be_set_by_env(monkeypatch):
    monkeypatch.setenv("RAG_TEMPERATURE", "0.2")
    assert load_config().llm.temperature == 0.2


def test_null_env_value_clears_a_setting(monkeypatch):
    monkeypatch.setenv("RAG_TEMPERATURE", "null")
    assert load_config().llm.temperature is None
