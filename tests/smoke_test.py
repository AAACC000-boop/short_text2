"""
Smoke tests for the summarization project.

This module provides lightweight smoke tests for infer.py and api.py
without requiring a trained model. Tests use the base T5 model for validation.

Usage:
    python tests/smoke_test.py

Environment:
    - Uses conda environment "yolov11" if available
    - Falls back to system Python otherwise
"""

import sys
import os
import unittest
import tempfile
import threading
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestImports(unittest.TestCase):
    """Test that all modules can be imported without errors."""

    def test_import_dataset(self):
        """Test dataset module imports."""
        from dataset import SAMSumDataset, get_tokenizer, NewsSummaryDataset
        self.assertTrue(True)

    def test_import_infer(self):
        """Test infer module imports."""
        import infer
        self.assertTrue(hasattr(infer, 'SummaryGenerator'))
        self.assertTrue(hasattr(infer, 'main'))

    def test_import_api(self):
        """Test api module imports."""
        import api
        self.assertTrue(hasattr(api, 'app'))
        self.assertTrue(hasattr(api, 'service'))
        self.assertTrue(hasattr(api, 'GeneratorService'))

    def test_import_train(self):
        """Test train module imports."""
        import train
        self.assertTrue(hasattr(train, 'main'))

    def test_import_eval(self):
        """Test eval module imports."""
        import eval
        self.assertTrue(hasattr(eval, 'main'))


class TestSummaryGenerator(unittest.TestCase):
    """Smoke tests for SummaryGenerator class in infer.py."""

    @classmethod
    def setUpClass(cls):
        """Set up test class - use small base model for smoke testing."""
        cls.model_name = "google/flan-t5-small"
        cls.test_text = "John: Hey, are you coming to the party? Sarah: Yes, I'll be there!"

    def test_generator_initialization(self):
        """Test SummaryGenerator can be initialized with base model."""
        from infer import SummaryGenerator

        # Use CPU for CI environment
        generator = SummaryGenerator(
            model_path=self.model_name,
            device="cpu",
            max_source_length=128,
            max_target_length=32
        )

        self.assertIsNotNone(generator)
        self.assertEqual(generator.model_path, self.model_name)
        self.assertEqual(generator.device, "cpu")
        self.assertIsNotNone(generator.tokenizer)
        self.assertIsNotNone(generator.model)

    def test_generation_config(self):
        """Test generation configuration methods."""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path=self.model_name,
            device="cpu",
            max_target_length=64,
            num_beams=4,
            length_penalty=2.0
        )

        # Test default config
        config = generator.get_generation_config()
        self.assertEqual(config["max_length"], 64)
        self.assertEqual(config["num_beams"], 4)
        self.assertEqual(config["length_penalty"], 2.0)
        self.assertTrue(config["early_stopping"])

        # Test custom config
        custom_config = generator.get_generation_config(
            max_target_length=32,
            num_beams=2,
            length_penalty=1.5
        )
        self.assertEqual(custom_config["max_length"], 32)
        self.assertEqual(custom_config["num_beams"], 2)
        self.assertEqual(custom_config["length_penalty"], 1.5)

    def test_model_info(self):
        """Test model info retrieval."""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path=self.model_name,
            device="cpu"
        )

        info = generator.get_model_info()
        self.assertIn("model_path", info)
        self.assertIn("device", info)
        self.assertIn("max_source_length", info)
        self.assertEqual(info["model_path"], self.model_name)

    def test_summary_stats(self):
        """Test summary statistics calculation."""
        from infer import SummaryGenerator

        text = "This is a test input text with some content."
        summary = "Test summary."

        stats = SummaryGenerator.get_summary_stats(text, summary)
        self.assertIn("input_length", stats)
        self.assertIn("summary_length", stats)
        self.assertIn("compression_ratio", stats)
        self.assertEqual(stats["input_length"], len(text))
        self.assertEqual(stats["summary_length"], len(summary))

    def test_preprocess_text(self):
        """Test text preprocessing."""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path=self.model_name,
            device="cpu"
        )

        text = "Hello world"
        processed = generator.preprocess_text(text)
        self.assertTrue(processed.startswith("summarize: "))
        self.assertIn(text, processed)

    def test_generate_single(self):
        """Test single text generation (smoke test - not quality check)."""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path=self.model_name,
            device="cpu",
            max_target_length=16,
            num_beams=1  # Use greedy decoding for speed
        )

        summary = generator.generate(self.test_text)
        self.assertIsInstance(summary, str)
        self.assertGreater(len(summary), 0)

    def test_generate_batch(self):
        """Test batch generation."""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path=self.model_name,
            device="cpu",
            max_target_length=16,
            num_beams=1
        )

        texts = [
            "First test text.",
            "Second test text with more content."
        ]

        summaries = generator.generate_batch(texts, batch_size=2)
        self.assertEqual(len(summaries), len(texts))
        for summary in summaries:
            self.assertIsInstance(summary, str)


class TestAPI(unittest.TestCase):
    """Smoke tests for FastAPI application in api.py."""

    @classmethod
    def setUpClass(cls):
        """Set up test class."""
        from fastapi.testclient import TestClient
        import api

        cls.model_name = "google/flan-t5-small"
        # Configure service to use base model
        api.service.configure(model_path=cls.model_name, device="cpu")
        cls.client = TestClient(api.app)

    def test_root_endpoint(self):
        """Test root endpoint returns HTML."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers.get("content-type", ""))
        self.assertIn("Summarization", response.text)

    def test_health_endpoint_with_model(self):
        """Test health endpoint returns 200 when model is loaded."""
        # Model is loaded in setUpClass, so health check should pass
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("model", data)

    def test_summarize_endpoint_validation(self):
        """Test summarize endpoint input validation."""
        # Test empty text
        response = self.client.post("/summarize", json={"text": ""})
        self.assertEqual(response.status_code, 422)  # Validation error

        # Test invalid max_target_length (too small)
        response = self.client.post("/summarize", json={
            "text": "Test",
            "max_target_length": 4
        })
        self.assertEqual(response.status_code, 422)

        # Test invalid num_beams (too large)
        response = self.client.post("/summarize", json={
            "text": "Test",
            "num_beams": 10
        })
        self.assertEqual(response.status_code, 422)

    def test_summarize_batch_endpoint_validation(self):
        """Test batch summarize endpoint input validation."""
        # Test empty texts list
        response = self.client.post("/summarize/batch", json={"texts": []})
        self.assertEqual(response.status_code, 422)

        # Test too many texts
        response = self.client.post("/summarize/batch", json={
            "texts": ["test"] * 40
        })
        self.assertEqual(response.status_code, 422)

        # Test invalid batch_size
        response = self.client.post("/summarize/batch", json={
            "texts": ["test"],
            "batch_size": 0
        })
        self.assertEqual(response.status_code, 422)

    def test_docs_endpoint(self):
        """Test API documentation endpoints."""
        response = self.client.get("/docs")
        self.assertEqual(response.status_code, 200)

        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("paths", data)
        self.assertIn("/summarize", data["paths"])


class TestRequestModels(unittest.TestCase):
    """Test Pydantic request models."""

    def test_summary_request_validation(self):
        """Test SummaryRequest model validation."""
        from api import SummaryRequest

        # Valid request
        req = SummaryRequest(text="Test text")
        self.assertEqual(req.text, "Test text")
        self.assertIsNone(req.max_target_length)

        # Valid with all fields
        req = SummaryRequest(
            text="Test",
            max_target_length=64,
            num_beams=4,
            length_penalty=2.0
        )
        self.assertEqual(req.max_target_length, 64)

    def test_batch_summary_request_validation(self):
        """Test BatchSummaryRequest model validation."""
        from api import BatchSummaryRequest

        req = BatchSummaryRequest(texts=["Text 1", "Text 2"])
        self.assertEqual(len(req.texts), 2)
        self.assertEqual(req.batch_size, 4)  # default


class TestDataset(unittest.TestCase):
    """Smoke tests for dataset module."""

    def test_tokenizer_loading(self):
        """Test tokenizer can be loaded."""
        from dataset import get_tokenizer

        tokenizer = get_tokenizer("google/flan-t5-small")
        self.assertIsNotNone(tokenizer)

    def test_dataset_initialization(self):
        """Test dataset initialization (may download data)."""
        from dataset import SAMSumDataset, get_tokenizer

        tokenizer = get_tokenizer("google/flan-t5-small")

        # Limit to small subset for testing
        try:
            dataset = SAMSumDataset(
                tokenizer=tokenizer,
                split="test",
                max_source_length=128,
                max_target_length=32
            )
            self.assertGreater(len(dataset), 0)

            # Test getting an item
            item = dataset[0]
            self.assertIn("input_ids", item)
            self.assertIn("attention_mask", item)
            self.assertIn("labels", item)
        except Exception as e:
            # Dataset download might fail in CI, skip in that case
            self.skipTest(f"Dataset loading failed (possibly network): {e}")


def run_tests():
    """Run all smoke tests."""
    print("=" * 60)
    print("Running Smoke Tests for Summarization Project")
    print("=" * 60)
    print()

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestImports))
    suite.addTests(loader.loadTestsFromTestCase(TestSummaryGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestAPI))
    suite.addTests(loader.loadTestsFromTestCase(TestRequestModels))
    suite.addTests(loader.loadTestsFromTestCase(TestDataset))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print()
    print("=" * 60)
    if result.wasSuccessful():
        print("✓ All smoke tests passed!")
    else:
        print("✗ Some tests failed")
    print("=" * 60)

    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
