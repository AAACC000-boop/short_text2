"""
Smoke tests for the summarization project.
These tests do not require trained models or large datasets.
"""

import sys
import pytest
from typing import List

# Add project root to path
sys.path.insert(0, '.')


class TestInferSmoke:
    """Smoke tests for infer.py module"""

    def test_import_infer_module(self):
        """Test that infer module can be imported"""
        from infer import SummaryGenerator
        assert SummaryGenerator is not None

    def test_summary_generator_initialization(self):
        """Test that SummaryGenerator can be initialized with base model"""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path='google/flan-t5-small',
            device='cpu',
            max_source_length=128,
            max_target_length=32
        )
        assert generator is not None
        assert generator.model is not None
        assert generator.tokenizer is not None

    def test_single_text_generation(self):
        """Test single text summarization"""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path='google/flan-t5-small',
            device='cpu',
            max_source_length=128,
            max_target_length=32
        )

        test_text = """John: Hey, are you free tonight?
        Sarah: I think so. What do you have in mind?
        John: I was thinking we could go to the new restaurant downtown."""

        summary = generator.generate(test_text)
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_batch_generation(self):
        """Test batch summarization"""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path='google/flan-t5-small',
            device='cpu',
            max_source_length=128,
            max_target_length=32
        )

        texts = [
            "Tom: Please send me the report by 3 PM. Mary: Sure, I will send it before the deadline.",
            "The weather is nice today. We should go for a walk in the park.",
            "Team: The sprint deadline is next Friday. Let's focus on the critical tasks."
        ]

        summaries = generator.generate_batch(texts, batch_size=2)
        assert isinstance(summaries, list)
        assert len(summaries) == len(texts)
        for summary in summaries:
            assert isinstance(summary, str)
            assert len(summary) > 0

    def test_preprocess_text(self):
        """Test text preprocessing"""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path='google/flan-t5-small',
            device='cpu'
        )

        text = "Hello world"
        processed = generator.preprocess_text(text)
        assert processed.startswith("summarize: ")
        assert text in processed

    def test_get_generation_config(self):
        """Test generation config"""
        from infer import SummaryGenerator

        generator = SummaryGenerator(
            model_path='google/flan-t5-small',
            device='cpu',
            max_target_length=64,
            num_beams=4,
            length_penalty=2.0
        )

        config = generator.get_generation_config()
        assert config['max_length'] == 64
        assert config['num_beams'] == 4
        assert config['length_penalty'] == 2.0
        assert config['early_stopping'] is True


class TestAPISmoke:
    """Smoke tests for api.py module"""

    def test_import_api_module(self):
        """Test that api module can be imported"""
        from api import app, service, GeneratorService
        assert app is not None
        assert service is not None
        assert GeneratorService is not None

    def test_api_basic_setup(self):
        """Test FastAPI app basic configuration"""
        from api import app

        assert app.title == "Short Text Summarization API"
        assert app.version is not None

    def test_health_endpoint(self):
        """Test health check endpoint"""
        from api import app, service
        from fastapi.testclient import TestClient

        # Configure service to use base model
        service.configure(model_path='google/flan-t5-small', device='cpu')

        client = TestClient(app)
        response = client.get('/health')
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'ok'
        assert 'model' in data

    def test_root_endpoint(self):
        """Test root endpoint returns HTML"""
        from api import app, service
        from fastapi.testclient import TestClient

        service.configure(model_path='google/flan-t5-small', device='cpu')

        client = TestClient(app)
        response = client.get('/')
        assert response.status_code == 200
        assert 'text/html' in response.headers['content-type']

    def test_summarize_endpoint(self):
        """Test single summarization endpoint"""
        from api import app, service
        from fastapi.testclient import TestClient

        service.configure(model_path='google/flan-t5-small', device='cpu')

        client = TestClient(app)

        response = client.post('/summarize', json={
            'text': 'Alice: Hello Bob, how are you? Bob: I am fine, thank you! Alice: Great, see you tomorrow!'
        })
        assert response.status_code == 200
        data = response.json()
        assert 'summary' in data
        assert 'stats' in data
        assert 'generation_config' in data
        assert len(data['summary']) > 0

    def test_batch_summarize_endpoint(self):
        """Test batch summarization endpoint"""
        from api import app, service
        from fastapi.testclient import TestClient

        service.configure(model_path='google/flan-t5-small', device='cpu')

        client = TestClient(app)

        response = client.post('/summarize/batch', json={
            'texts': [
                'A: Let us meet at 5 PM. B: Perfect, I will be there.',
                'The project deadline is next Friday. We need to work hard.'
            ],
            'batch_size': 2
        })
        assert response.status_code == 200
        data = response.json()
        assert 'count' in data
        assert 'items' in data
        assert data['count'] == 2
        assert len(data['items']) == 2


class TestDatasetSmoke:
    """Smoke tests for dataset.py module"""

    def test_import_dataset_module(self):
        """Test that dataset module can be imported"""
        from dataset import get_tokenizer, SAMSumDataset, NewsSummaryDataset
        assert get_tokenizer is not None
        assert SAMSumDataset is not None

    def test_get_tokenizer(self):
        """Test tokenizer loading"""
        from dataset import get_tokenizer

        tokenizer = get_tokenizer('google/flan-t5-small')
        assert tokenizer is not None
        assert hasattr(tokenizer, 'encode')
        assert hasattr(tokenizer, 'decode')

    def test_tokenizer_basic_functionality(self):
        """Test tokenizer basic functionality"""
        from dataset import get_tokenizer

        tokenizer = get_tokenizer('google/flan-t5-small')

        text = "Hello, this is a test message."
        encoded = tokenizer.encode(text)
        assert isinstance(encoded, list)
        assert len(encoded) > 0

        decoded = tokenizer.decode(encoded, skip_special_tokens=True)
        assert isinstance(decoded, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--timeout=120"])