"""
Smoke tests for short text summarization project.

These tests verify that the key entry points work correctly without
requiring full model training or heavy GPU resources.
"""

import os
import sys
import json
import time
import signal
import subprocess
from pathlib import Path
from typing import Generator

import pytest
import torch


PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestDatasetModule:
    """Tests for dataset.py module."""

    def test_import_dataset_module(self):
        """Test that dataset module can be imported."""
        from dataset import SAMSumDataset, get_tokenizer, NewsSummaryDataset
        assert SAMSumDataset is not None
        assert get_tokenizer is not None
        assert NewsSummaryDataset is not None

    def test_get_tokenizer(self):
        """Test tokenizer loading."""
        from dataset import get_tokenizer
        tokenizer = get_tokenizer("google/flan-t5-small")
        assert tokenizer is not None
        assert tokenizer.pad_token_id is not None

    def test_tokenizer_encode_decode(self):
        """Test tokenizer encode/decode functionality."""
        from dataset import get_tokenizer
        tokenizer = get_tokenizer("google/flan-t5-small")
        
        text = "summarize: Hello, this is a test."
        encoded = tokenizer(text, return_tensors="pt")
        assert "input_ids" in encoded
        assert "attention_mask" in encoded
        
        decoded = tokenizer.decode(encoded["input_ids"][0], skip_special_tokens=True)
        assert "summarize:" in decoded or "Hello" in decoded


class TestInferModule:
    """Tests for infer.py module."""

    def test_import_infer_module(self):
        """Test that infer module can be imported."""
        from infer import SummaryGenerator
        assert SummaryGenerator is not None

    def test_summary_generator_init_with_base_model(self):
        """Test SummaryGenerator initialization with base model."""
        from infer import SummaryGenerator
        
        generator = SummaryGenerator(
            model_path="google/flan-t5-small",
            device="cpu",
            max_source_length=128,
            max_target_length=32
        )
        
        assert generator.device == "cpu"
        assert generator.max_source_length == 128
        assert generator.max_target_length == 32
        assert generator.model is not None
        assert generator.tokenizer is not None

    def test_preprocess_text(self):
        """Test text preprocessing adds correct prefix."""
        from infer import SummaryGenerator
        
        generator = SummaryGenerator(
            model_path="google/flan-t5-small",
            device="cpu"
        )
        
        text = "This is a test dialogue."
        processed = generator.preprocess_text(text)
        assert processed.startswith("summarize: ")
        assert "This is a test dialogue." in processed

    def test_get_generation_config(self):
        """Test generation config generation."""
        from infer import SummaryGenerator
        
        generator = SummaryGenerator(
            model_path="google/flan-t5-small",
            device="cpu",
            max_target_length=64,
            num_beams=4,
            length_penalty=2.0
        )
        
        config = generator.get_generation_config()
        assert config["max_length"] == 64
        assert config["num_beams"] == 4
        assert config["length_penalty"] == 2.0
        assert config["early_stopping"] is True

    def test_get_model_info(self):
        """Test model info retrieval."""
        from infer import SummaryGenerator
        
        generator = SummaryGenerator(
            model_path="google/flan-t5-small",
            device="cpu"
        )
        
        info = generator.get_model_info()
        assert "model_path" in info
        assert "device" in info
        assert info["device"] == "cpu"

    def test_get_summary_stats(self):
        """Test summary statistics calculation."""
        from infer import SummaryGenerator
        
        text = "This is a long input text for testing."
        summary = "Short summary."
        
        stats = SummaryGenerator.get_summary_stats(text, summary)
        
        assert stats["input_length"] == len(text)
        assert stats["summary_length"] == len(summary)
        assert 0 < stats["compression_ratio"] < 1

    def test_generate_single_text(self):
        """Test single text generation (lightweight)."""
        from infer import SummaryGenerator
        
        generator = SummaryGenerator(
            model_path="google/flan-t5-small",
            device="cpu",
            max_source_length=128,
            max_target_length=16,
            num_beams=1
        )
        
        text = "John: Hello! Sarah: Hi there!"
        summary = generator.generate(text, max_target_length=16, num_beams=1)
        
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_generate_batch_texts(self):
        """Test batch text generation (lightweight)."""
        from infer import SummaryGenerator
        
        generator = SummaryGenerator(
            model_path="google/flan-t5-small",
            device="cpu",
            max_source_length=128,
            max_target_length=16,
            num_beams=1
        )
        
        texts = [
            "John: Hello!",
            "Sarah: Hi there!"
        ]
        
        summaries = generator.generate_batch(
            texts, 
            batch_size=2, 
            max_target_length=16, 
            num_beams=1
        )
        
        assert len(summaries) == 2
        assert all(isinstance(s, str) for s in summaries)
        assert all(len(s) > 0 for s in summaries)


class TestApiModule:
    """Tests for api.py module."""

    def test_import_api_module(self):
        """Test that api module can be imported."""
        from api import app, service, SummaryRequest, BatchSummaryRequest
        assert app is not None
        assert service is not None
        assert SummaryRequest is not None
        assert BatchSummaryRequest is not None

    def test_summary_request_validation(self):
        """Test SummaryRequest model validation."""
        from api import SummaryRequest
        
        valid_request = SummaryRequest(text="Test text")
        assert valid_request.text == "Test text"
        assert valid_request.max_target_length is None
        
        with pytest.raises(Exception):
            SummaryRequest(text="")

    def test_batch_summary_request_validation(self):
        """Test BatchSummaryRequest model validation."""
        from api import BatchSummaryRequest
        
        valid_request = BatchSummaryRequest(texts=["Text 1", "Text 2"])
        assert len(valid_request.texts) == 2
        assert valid_request.batch_size == 4
        
        with pytest.raises(Exception):
            BatchSummaryRequest(texts=[])
        
        with pytest.raises(Exception):
            BatchSummaryRequest(texts=["Test"] * 50)

    def test_generator_service_configure(self):
        """Test GeneratorService configuration."""
        from api import GeneratorService
        
        service = GeneratorService()
        service.configure(model_path="google/flan-t5-small", device="cpu")
        
        assert service.model_path == "google/flan-t5-small"
        assert service.device == "cpu"

    def test_generator_service_get_generator(self):
        """Test GeneratorService generator retrieval."""
        from api import GeneratorService
        
        service = GeneratorService()
        service.configure(model_path="google/flan-t5-small", device="cpu")
        
        generator = service.get_generator()
        assert generator is not None
        
        generator2 = service.get_generator()
        assert generator is generator2


class TestTrainModule:
    """Tests for train.py module."""

    def test_import_train_module(self):
        """Test that train module can be imported."""
        from train import set_seed, parse_args
        assert set_seed is not None
        assert parse_args is not None

    def test_set_seed_reproducibility(self):
        """Test that set_seed produces reproducible results."""
        from train import set_seed
        import numpy as np
        
        set_seed(42)
        t1 = torch.rand(3)
        n1 = np.random.rand(3)
        
        set_seed(42)
        t2 = torch.rand(3)
        n2 = np.random.rand(3)
        
        assert torch.allclose(t1, t2)
        assert np.allclose(n1, n2)


class TestEvalModule:
    """Tests for eval.py module."""

    def test_import_eval_module(self):
        """Test that eval module can be imported."""
        from eval import compute_rouge_scores, parse_args
        assert compute_rouge_scores is not None
        assert parse_args is not None

    def test_compute_rouge_scores(self):
        """Test ROUGE score computation."""
        from eval import compute_rouge_scores, ROUGE_AVAILABLE
        
        if not ROUGE_AVAILABLE:
            pytest.skip("rouge_score not installed")
        
        predictions = ["This is a summary."]
        references = ["This is a reference summary."]
        
        scores = compute_rouge_scores(predictions, references)
        
        assert "rouge1" in scores
        assert "rouge2" in scores
        assert "rougeL" in scores
        assert all(v >= 0 for v in scores.values())


class TestIntegration:
    """Integration tests for end-to-end workflows."""

    def test_infer_to_api_workflow(self):
        """Test that infer module works with api module."""
        from api import GeneratorService
        
        service = GeneratorService()
        service.configure(model_path="google/flan-t5-small", device="cpu")
        
        generator = service.get_generator()
        summary = generator.generate("Test input.", max_target_length=16, num_beams=1)
        
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_model_save_load_cycle(self, tmp_path):
        """Test model save and load cycle."""
        from infer import SummaryGenerator
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        
        save_path = str(tmp_path / "test_model")
        
        tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-small")
        model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-small")
        
        tokenizer.save_pretrained(save_path)
        model.save_pretrained(save_path)
        
        generator = SummaryGenerator(
            model_path=save_path,
            device="cpu",
            max_target_length=16,
            num_beams=1
        )
        
        summary = generator.generate("Test text", max_target_length=16, num_beams=1)
        assert isinstance(summary, str)


class TestApiEndpoints:
    """Test API endpoints with test client."""

    @pytest.fixture
    def test_client(self):
        """Create test client with model loaded."""
        from fastapi.testclient import TestClient
        from api import app, service
        
        service.configure(model_path="google/flan-t5-small", device="cpu")
        
        with TestClient(app) as client:
            yield client

    def test_health_endpoint(self, test_client):
        """Test /health endpoint."""
        response = test_client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "ok"
        assert "model" in data

    def test_summarize_endpoint(self, test_client):
        """Test /summarize endpoint."""
        response = test_client.post(
            "/summarize",
            json={"text": "John: Hello! Sarah: Hi there!"}
        )
        assert response.status_code == 200
        
        data = response.json()
        assert "summary" in data
        assert "stats" in data
        assert "generation_config" in data

    def test_summarize_batch_endpoint(self, test_client):
        """Test /summarize/batch endpoint."""
        response = test_client.post(
            "/summarize/batch",
            json={
                "texts": ["Hello world!", "This is a test."],
                "batch_size": 2
            }
        )
        assert response.status_code == 200
        
        data = response.json()
        assert "count" in data
        assert "items" in data
        assert data["count"] == 2

    def test_summarize_endpoint_validation_error(self, test_client):
        """Test /summarize endpoint with invalid input."""
        response = test_client.post(
            "/summarize",
            json={"text": ""}
        )
        assert response.status_code == 422

    def test_index_endpoint(self, test_client):
        """Test / endpoint returns HTML."""
        response = test_client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
