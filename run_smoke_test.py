#!/usr/bin/env python
"""
Quick smoke test script for local development.
Runs basic validation without requiring pytest.
"""

import sys
import subprocess

def run_command(cmd, description):
    """Run a command and print results"""
    print(f"\n{'='*60}")
    print(f"TEST: {description}")
    print(f"CMD: {cmd}")
    print('='*60)
    
    try:
        result = subprocess.run(
            [sys.executable, '-c', cmd] if isinstance(cmd, str) else cmd,
            capture_output=True,
            text=True,
            timeout=300
        )
        print("STDOUT:")
        print(result.stdout)
        if result.stderr:
            print("STDERR:")
            print(result.stderr)
        print(f"RETURN CODE: {result.returncode}")
        
        if result.returncode == 0:
            print("✅ TEST PASSED")
        else:
            print("❌ TEST FAILED")
            
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print("❌ TEST TIMED OUT (5 minutes)")
        return False
    except Exception as e:
        print(f"❌ TEST FAILED with exception: {e}")
        return False


def main():
    # Track results
    results = []
    
    # Test 1: Import all modules
    results.append(run_command("""
import sys
sys.path.insert(0, '.')
import torch
import transformers
import datasets
from infer import SummaryGenerator
from api import app, service
from dataset import get_tokenizer, SAMSumDataset
print('All modules imported successfully!')
print(f'Python: {sys.version}')
print(f'Torch: {torch.__version__}')
print(f'Transformers: {transformers.__version__}')
""", "Module imports"))
    
    # Test 2: SummaryGenerator initialization
    results.append(run_command("""
import sys
sys.path.insert(0, '.')
from infer import SummaryGenerator

generator = SummaryGenerator(
    model_path='google/flan-t5-small',
    device='cpu',
    max_source_length=128,
    max_target_length=32
)
print(f'Model loaded: {generator.model is not None}')
print(f'Tokenizer loaded: {generator.tokenizer is not None}')
print(f'Device: {generator.device}')
""", "SummaryGenerator initialization"))
    
    # Test 3: Single text generation
    results.append(run_command("""
import sys
sys.path.insert(0, '.')
from infer import SummaryGenerator

generator = SummaryGenerator(
    model_path='google/flan-t5-small',
    device='cpu',
    max_source_length=128,
    max_target_length=32
)

text = '''John: Hey Sarah, want to grab lunch?
Sarah: Sure, what time works for you?
John: How about 12:30 at the new sandwich place?
Sarah: Perfect, see you then!'''

summary = generator.generate(text)
print(f'Input: {text[:100]}...')
print(f'Summary: {summary}')
assert len(summary) > 0, 'Summary is empty!'
""", "Single text generation"))
    
    # Test 4: Batch generation
    results.append(run_command("""
import sys
sys.path.insert(0, '.')
from infer import SummaryGenerator

generator = SummaryGenerator(
    model_path='google/flan-t5-small',
    device='cpu',
    max_source_length=128,
    max_target_length=32
)

texts = [
    'Meeting at 3 PM in conference room.',
    'Please review the document by Friday.',
    'Team lunch is scheduled for tomorrow.'
]

summaries = generator.generate_batch(texts, batch_size=2)
print(f'Generated {len(summaries)} summaries:')
for i, s in enumerate(summaries):
    print(f'  {i+1}: {s}')
assert len(summaries) == 3
""", "Batch text generation"))
    
    # Test 5: API basic test
    results.append(run_command("""
import sys
sys.path.insert(0, '.')
from api import app, service
from fastapi.testclient import TestClient

service.configure(model_path='google/flan-t5-small', device='cpu')
client = TestClient(app)

# Health check
response = client.get('/health')
print(f'Health status: {response.status_code}')
assert response.status_code == 200

# Summarize
response = client.post('/summarize', json={
    'text': 'A: Let us have a meeting at 10 AM. B: Sounds good, I will prepare the agenda.'
})
print(f'Summarize status: {response.status_code}')
assert response.status_code == 200
data = response.json()
print(f'Summary: {data[\"summary\"]}')
""", "API endpoints test"))
    
    # Test 6: Command line infer.py
    print(f"\n{'='*60}")
    print("TEST: Command line infer.py")
    print('='*60)
    try:
        result = subprocess.run([
            sys.executable, 'infer.py',
            '--model_path', 'google/flan-t5-small',
            '--text', 'This is a test message from command line.',
            '--device', 'cpu'
        ], capture_output=True, text=True, timeout=120)
        print(result.stdout)
        if result.stderr:
            print("STDERR:")
            print(result.stderr)
        print(f"RETURN CODE: {result.returncode}")
        if result.returncode == 0:
            print("✅ TEST PASSED")
            results.append(True)
        else:
            print("❌ TEST FAILED")
            results.append(False)
    except Exception as e:
        print(f"❌ TEST FAILED: {e}")
        results.append(False)
    
    # Summary
    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    passed = sum(results)
    total = len(results)
    print(f"Tests Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✅ ALL TESTS PASSED!")
        return 0
    else:
        print(f"\n❌ {total - passed} TEST(S) FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())