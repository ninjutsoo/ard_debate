#!/usr/bin/env python3
"""
Test script for ARD debate system with small dataset.

This script tests the ARD system with a small dataset to validate
the implementation before scaling up.
"""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_loader import ARDDataLoader
from sectioner import ClinicalNoteSectioner
from agents import ProposerAgent, RefuterAgent, JudgeAgent
from orchestrator import ARDOrchestrator

# Mock provider for testing
class MockProvider:
    """Mock LLM provider for testing."""
    
    def __init__(self):
        self.call_count = 0
    
    def generate(self, system_prompt, user_prompt):
        """Generate mock response."""
        self.call_count += 1
        
        # Simple mock responses based on call count
        if self.call_count == 1:  # Proposer
            response = '''{
                "label": "yes",
                "rationale": "The clinical note contains evidence of tobacco use based on the patient's smoking history.",
                "citations": [
                    {
                        "quote": "Patient smokes 1 pack per day",
                        "start": 100,
                        "end": 130
                    }
                ]
            }'''
        elif self.call_count == 2:  # Refuter
            response = '''{
                "label": "no",
                "rationale": "Based on the non-cue evidence from assessment and plan sections, there is insufficient evidence of current tobacco use.",
                "citations": [
                    {
                        "quote": "Assessment shows no acute respiratory issues",
                        "start": 200,
                        "end": 250
                    }
                ]
            }'''
        else:  # Judge
            response = '''{
                "winner": "refuter",
                "reason": "The Refuter's argument is better supported by non-cue evidence from clinical assessment sections.",
                "issues": [],
                "final_label": "no"
            }'''
        
        return {
            'response': response,
            'metadata': {
                'model': 'mock',
                'tokens': 50,
                'call_count': self.call_count
            }
        }
    
    def get_provider_info(self):
        return {
            'provider': 'mock',
            'model': 'test_mock',
            'call_count': self.call_count
        }


def test_data_loader():
    """Test data loader functionality."""
    print("Testing Data Loader...")
    print("-" * 30)
    
    loader = ARDDataLoader()
    
    # Test loading aligned notes
    try:
        df = loader.load_aligned_notes()
        print(f"✓ Loaded {len(df)} aligned notes")
        print(f"  Columns: {len(df.columns)}")
        print(f"  Sample columns: {df.columns[:5].tolist()}")
    except Exception as e:
        print(f"✗ Error loading aligned notes: {e}")
        return False
    
    # Test case selection
    try:
        test_cases = loader.select_test_cases(
            target_category="behavior_tobacco",
            n_cases=10,
            use_flip_cases=True,
            min_cue_density=0.05
        )
        print(f"✓ Selected {len(test_cases)} test cases")
        
        if len(test_cases) > 0:
            first_case = test_cases.iloc[0]
            print(f"  First case ID: {first_case['note_row_id']}")
            if 'cue_density' in first_case:
                print(f"  Cue density: {first_case['cue_density']:.3f}")
    except Exception as e:
        print(f"✗ Error selecting test cases: {e}")
        return False
    
    return True


def test_sectioner():
    """Test sectioner functionality."""
    print("\nTesting Sectioner...")
    print("-" * 30)
    
    sectioner = ClinicalNoteSectioner()
    
    # Test with sample clinical note
    sample_note = """
CHIEF COMPLAINT: Chest pain

HISTORY OF PRESENT ILLNESS:
Patient presents with chest pain that started 2 days ago.

SOCIAL HISTORY:
Patient is a 45-year-old male who smokes 1 pack per day for 20 years.

ASSESSMENT AND PLAN:
1. Chest pain - likely musculoskeletal
   - Recommend ibuprofen 600mg TID
2. Smoking cessation counseling discussed

MEDICATIONS:
- Ibuprofen 600mg TID

LABS:
CBC, CMP pending
"""
    
    try:
        # Test section extraction
        sections = sectioner.extract_sections(sample_note)
        print(f"✓ Extracted {len(sections)} sections")
        for section in sections:
            print(f"  - {section['header']} (excluded: {section['is_excluded']})")
        
        # Test non-cue extraction
        cue_spans = [
            {'start': 200, 'end': 250, 'text': 'smokes 1 pack per day', 'cue_type': 'behavior_tobacco'}
        ]
        
        result = sectioner.extract_non_cue_text(sample_note, cue_spans, "behavior_tobacco")
        print(f"✓ Non-cue extraction completed")
        print(f"  Coverage: {result['coverage_percentage']:.1f}%")
        print(f"  Sections used: {result['sections_used']}")
        print(f"  Non-cue text length: {len(result['non_cue_text'])} chars")
        
    except Exception as e:
        print(f"✗ Error in sectioner: {e}")
        return False
    
    return True


def test_agents():
    """Test agent functionality."""
    print("\nTesting Agents...")
    print("-" * 30)
    
    provider = MockProvider()
    
    try:
        # Test Proposer
        proposer = ProposerAgent(provider, "behavior_tobacco")
        context = {
            'text': 'Patient is a 45-year-old male who smokes 1 pack per day.',
            'non_cue_text': 'Patient presents with chest pain. Assessment shows musculoskeletal pain.',
            'non_cue_sentences': [
                {'text': 'Patient presents with chest pain.', 'start': 0, 'end': 35},
                {'text': 'Assessment shows musculoskeletal pain.', 'start': 36, 'end': 75}
            ]
        }
        
        proposer_response = proposer.generate_response(context)
        print(f"✓ Proposer response: {proposer_response['label']}")
        print(f"  Rationale: {proposer_response['rationale'][:50]}...")
        
        # Test Refuter
        refuter = RefuterAgent(provider, "behavior_tobacco")
        context['proposer_label'] = proposer_response['label']
        refuter_response = refuter.generate_response(context)
        print(f"✓ Refuter response: {refuter_response['label']}")
        print(f"  Rationale: {refuter_response['rationale'][:50]}...")
        
        # Test Judge
        judge = JudgeAgent(provider, "behavior_tobacco")
        context['proposer_response'] = proposer_response
        context['refuter_response'] = refuter_response
        judge_response = judge.generate_response(context)
        print(f"✓ Judge response: {judge_response['winner']}")
        print(f"  Final label: {judge_response['final_label']}")
        
    except Exception as e:
        print(f"✗ Error testing agents: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def test_orchestrator():
    """Test orchestrator functionality."""
    print("\nTesting Orchestrator...")
    print("-" * 30)
    
    try:
        orchestrator = ARDOrchestrator(MockProvider())
        
        # Test single case
        print("Testing single case...")
        result = orchestrator.run_ard_debate(
            note_row_id=5,  # Use a known case ID
            target_category="behavior_tobacco"
        )
        
        if 'error' in result:
            print(f"✗ Error in single case: {result['error']}")
            return False
        
        print(f"✓ Single case completed")
        print(f"  Final decision: {result['final_decision']['label']}")
        print(f"  Winner: {result['final_decision']['winner']}")
        print(f"  Non-cue coverage: {result.get('non_cue_coverage', 0):.1f}%")
        
    except Exception as e:
        print(f"✗ Error testing orchestrator: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def test_small_batch():
    """Test small batch evaluation."""
    print("\nTesting Small Batch Evaluation...")
    print("-" * 30)
    
    try:
        orchestrator = ARDOrchestrator(MockProvider())
        
        # Run small batch
        results = orchestrator.run_batch_evaluation(
            target_category="behavior_tobacco",
            n_cases=5,  # Very small for testing
            use_flip_cases=True,
            min_cue_density=0.05
        )
        
        print(f"✓ Batch evaluation completed")
        print(f"  Total cases: {results['total_cases']}")
        print(f"  Successful: {results['successful_cases']}")
        print(f"  Failed: {results['failed_cases']}")
        
        if results['summary_stats']:
            stats = results['summary_stats']
            print(f"  Summary stats:")
            print(f"    Proposer yes rate: {stats.get('proposer_yes_rate', 0):.2f}")
            print(f"    Refuter yes rate: {stats.get('refuter_yes_rate', 0):.2f}")
            print(f"    Judge refuter wins: {stats.get('judge_refuter_wins', 0)}")
            print(f"    Final yes rate: {stats.get('final_yes_rate', 0):.2f}")
        
    except Exception as e:
        print(f"✗ Error in batch evaluation: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def main():
    """Run all tests."""
    logging.basicConfig(level=logging.INFO)
    
    print("ARD Debate System - Small Dataset Test")
    print("=" * 50)
    
    tests = [
        ("Data Loader", test_data_loader),
        ("Sectioner", test_sectioner),
        ("Agents", test_agents),
        ("Orchestrator", test_orchestrator),
        ("Small Batch", test_small_batch)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"✓ {test_name} PASSED")
            else:
                print(f"✗ {test_name} FAILED")
        except Exception as e:
            print(f"✗ {test_name} FAILED with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! ARD system is ready for larger evaluation.")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
