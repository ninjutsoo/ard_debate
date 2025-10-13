"""
ARD Orchestrator: End-to-end ARD debate system.

Coordinates the Proposer, Refuter, and Judge agents to perform
Adversarial Rationale Debate on clinical notes.
"""

import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path
import pandas as pd

from data_loader import ARDDataLoader
from sectioner import ClinicalNoteSectioner
from agents import ProposerAgent, RefuterAgent, JudgeAgent

logger = logging.getLogger(__name__)


class ARDOrchestrator:
    """Orchestrator for ARD debate system."""
    
    def __init__(self, 
                 provider,
                 data_root: str = "/home/amin/Dropbox/code/SDOH",
                 output_dir: str = "/home/amin/Dropbox/code/SDOH/ard_debate/out"):
        """Initialize orchestrator."""
        self.provider = provider
        self.data_loader = ARDDataLoader(data_root)
        self.sectioner = ClinicalNoteSectioner()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize agents
        self.proposer = None
        self.refuter = None
        self.judge = None
    
    def setup_agents(self, target_category: str):
        """Setup agents for target category."""
        self.proposer = ProposerAgent(self.provider, target_category)
        self.refuter = RefuterAgent(self.provider, target_category)
        self.judge = JudgeAgent(self.provider, target_category)
        
        logger.info(f"Setup agents for target category: {target_category}")
    
    def run_ard_debate(self, 
                      note_row_id: int, 
                      target_category: str,
                      run_id: str = None) -> Dict[str, Any]:
        """
        Run ARD debate for a single case.
        
        Args:
            note_row_id: Note row ID
            target_category: Target SBDH category
            run_id: Optional run ID for tracking
            
        Returns:
            Dictionary with debate results and metadata
        """
        if run_id is None:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Setup agents if not already done
        if self.proposer is None or self.refuter is None or self.judge is None:
            self.setup_agents(target_category)
        
        logger.info(f"Running ARD debate for note {note_row_id}, category {target_category}")
        
        try:
            # Get case information
            case_info = self.data_loader.get_case_info(note_row_id, target_category)
            
            # Extract non-cue text
            non_cue_result = self.sectioner.extract_non_cue_text(
                case_info['text'], 
                case_info['cue_spans'], 
                target_category
            )
            
            # Prepare context for agents
            context = {
                'text': case_info['text'],
                'non_cue_text': non_cue_result['non_cue_text'],
                'non_cue_sentences': non_cue_result['sentences'],
                'cue_spans': case_info['cue_spans'],
                'ground_truth': case_info['ground_truth']
            }
            
            # Run Proposer
            logger.info("Running Proposer agent...")
            proposer_response = self.proposer.generate_response(context)
            
            # Update context with Proposer response
            context['proposer_label'] = proposer_response['label']
            context['proposer_response'] = proposer_response
            
            # Run Refuter
            logger.info("Running Refuter agent...")
            refuter_response = self.refuter.generate_response(context)
            
            # Update context with Refuter response
            context['refuter_response'] = refuter_response
            
            # Run Judge
            logger.info("Running Judge agent...")
            judge_response = self.judge.generate_response(context)
            
            # Validate citations
            citation_validation = self.sectioner.validate_citations(
                refuter_response['citations'],
                non_cue_result['sentences']
            )
            
            # Compile results
            results = {
                'run_id': run_id,
                'timestamp': datetime.now().isoformat(),
                'note_row_id': int(note_row_id),
                'target_category': target_category,
                'ground_truth': bool(case_info['ground_truth']),
                'cue_density': float(case_info['cue_density']),
                'total_cue_spans': int(case_info['total_cue_spans']),
                'non_cue_coverage': float(non_cue_result['coverage_percentage']),
                'sections_used': non_cue_result['sections_used'],
                'sections_excluded': non_cue_result['sections_excluded'],
                'proposer_response': proposer_response,
                'refuter_response': refuter_response,
                'judge_response': judge_response,
                'citation_validation': citation_validation,
                'final_decision': {
                    'label': judge_response['final_label'],
                    'winner': judge_response['winner'],
                    'reason': judge_response['reason']
                }
            }
            
            logger.info(f"ARD debate completed for note {note_row_id}")
            return results
            
        except Exception as e:
            logger.error(f"Error in ARD debate for note {note_row_id}: {e}")
            return {
                'run_id': run_id,
                'timestamp': datetime.now().isoformat(),
                'note_row_id': int(note_row_id),
                'target_category': target_category,
                'error': str(e),
                'final_decision': {
                    'label': 'unknown',
                    'winner': 'abstain',
                    'reason': f'Error: {str(e)}'
                }
            }
    
    def run_batch_evaluation(self, 
                            target_category: str,
                            n_cases: int = 100,
                            use_flip_cases: bool = True,
                            min_cue_density: float = 0.1) -> Dict[str, Any]:
        """
        Run ARD evaluation on a batch of cases.
        
        Args:
            target_category: Target SBDH category
            n_cases: Number of cases to evaluate
            use_flip_cases: Whether to prioritize flip cases
            min_cue_density: Minimum cue density for case selection
            
        Returns:
            Dictionary with batch results and metadata
        """
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        logger.info(f"Starting batch ARD evaluation: {target_category}, {n_cases} cases")
        
        # Setup agents
        self.setup_agents(target_category)
        
        # Select test cases
        test_cases = self.data_loader.select_test_cases(
            target_category=target_category,
            n_cases=n_cases,
            use_flip_cases=use_flip_cases,
            min_cue_density=min_cue_density
        )
        
        logger.info(f"Selected {len(test_cases)} test cases")
        
        # Run ARD debate on each case
        results = []
        successful_cases = 0
        failed_cases = 0
        
        for i, case in test_cases.iterrows():
            note_row_id = case['note_row_id']
            logger.info(f"Processing case {i+1}/{len(test_cases)}: {note_row_id}")
            
            result = self.run_ard_debate(note_row_id, target_category, run_id)
            results.append(result)
            
            if 'error' in result:
                failed_cases += 1
            else:
                successful_cases += 1
        
        # Compile batch results
        batch_results = {
            'run_id': run_id,
            'timestamp': datetime.now().isoformat(),
            'target_category': target_category,
            'total_cases': len(test_cases),
            'successful_cases': successful_cases,
            'failed_cases': failed_cases,
            'case_results': results,
            'summary_stats': self._compute_summary_stats(results)
        }
        
        # Save results
        self._save_batch_results(batch_results, run_id)
        
        logger.info(f"Batch evaluation completed: {successful_cases} successful, {failed_cases} failed")
        return batch_results
    
    def _compute_summary_stats(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute summary statistics from batch results."""
        successful_results = [r for r in results if 'error' not in r]
        
        if not successful_results:
            return {'error': 'No successful results to analyze'}
        
        # Basic counts
        total_cases = len(successful_results)
        proposer_yes = sum(1 for r in successful_results if r['proposer_response']['label'] == 'yes')
        refuter_yes = sum(1 for r in successful_results if r['refuter_response']['label'] == 'yes')
        judge_proposer_wins = sum(1 for r in successful_results if r['judge_response']['winner'] == 'proposer')
        judge_refuter_wins = sum(1 for r in successful_results if r['judge_response']['winner'] == 'refuter')
        judge_abstains = sum(1 for r in successful_results if r['judge_response']['winner'] == 'abstain')
        
        # Final decisions
        final_yes = sum(1 for r in successful_results if r['final_decision']['label'] == 'yes')
        final_no = sum(1 for r in successful_results if r['final_decision']['label'] == 'no')
        final_unknown = sum(1 for r in successful_results if r['final_decision']['label'] == 'unknown')
        
        # Coverage stats
        coverage_pcts = [r['non_cue_coverage'] for r in successful_results if 'non_cue_coverage' in r]
        avg_coverage = sum(coverage_pcts) / len(coverage_pcts) if coverage_pcts else 0.0
        
        return {
            'total_cases': total_cases,
            'proposer_yes_rate': proposer_yes / total_cases,
            'refuter_yes_rate': refuter_yes / total_cases,
            'judge_proposer_wins': judge_proposer_wins,
            'judge_refuter_wins': judge_refuter_wins,
            'judge_abstains': judge_abstains,
            'final_yes_rate': final_yes / total_cases,
            'final_no_rate': final_no / total_cases,
            'final_unknown_rate': final_unknown / total_cases,
            'avg_non_cue_coverage': avg_coverage
        }
    
    def _save_batch_results(self, batch_results: Dict[str, Any], run_id: str):
        """Save batch results to files."""
        # Save JSONL results
        jsonl_file = self.output_dir / f"ard_predictions_{batch_results['target_category']}_{run_id}.jsonl"
        with open(jsonl_file, 'w') as f:
            for result in batch_results['case_results']:
                f.write(json.dumps(result) + '\n')
        
        # Save summary
        summary_file = self.output_dir / f"run_metadata_{run_id}.json"
        with open(summary_file, 'w') as f:
            json.dump({
                'run_id': run_id,
                'timestamp': batch_results['timestamp'],
                'target_category': batch_results['target_category'],
                'total_cases': batch_results['total_cases'],
                'successful_cases': batch_results['successful_cases'],
                'failed_cases': batch_results['failed_cases'],
                'summary_stats': batch_results['summary_stats'],
                'provider_info': self.provider.get_provider_info() if hasattr(self.provider, 'get_provider_info') else {}
            }, f, indent=2)
        
        logger.info(f"Saved results to {jsonl_file} and {summary_file}")


def main():
    """Test the orchestrator with a small dataset."""
    logging.basicConfig(level=logging.INFO)
    
    # Mock provider for testing
    class MockProvider:
        def generate(self, system_prompt, user_prompt):
            return {
                'response': '''{
                    "label": "yes",
                    "rationale": "Mock response for testing",
                    "citations": [
                        {
                            "quote": "Mock citation",
                            "start": 0,
                            "end": 10
                        }
                    ]
                }''',
                'metadata': {'model': 'mock', 'tokens': 50}
            }
        
        def get_provider_info(self):
            return {'provider': 'mock', 'model': 'test'}
    
    print("Testing ARD Orchestrator")
    print("=" * 50)
    
    # Initialize orchestrator
    orchestrator = ARDOrchestrator(MockProvider())
    
    # Test with small dataset
    try:
        results = orchestrator.run_batch_evaluation(
            target_category="behavior_tobacco",
            n_cases=5,  # Very small for testing
            use_flip_cases=True,
            min_cue_density=0.05
        )
        
        print(f"Batch evaluation completed:")
        print(f"  Total cases: {results['total_cases']}")
        print(f"  Successful: {results['successful_cases']}")
        print(f"  Failed: {results['failed_cases']}")
        print(f"  Summary stats: {results['summary_stats']}")
        
    except Exception as e:
        print(f"Error in batch evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
