#!/usr/bin/env python3
"""
Analyze ARD evaluation results.

This script loads and analyzes the results from ARD evaluation runs.
"""

import sys
import json
import pandas as pd
from pathlib import Path
import argparse
from typing import Dict, Any, List

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))


def load_results(jsonl_file: str) -> List[Dict[str, Any]]:
    """Load results from JSONL file."""
    results = []
    with open(jsonl_file, 'r') as f:
        for line in f:
            results.append(json.loads(line.strip()))
    return results


def analyze_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze ARD results and compute metrics."""
    if not results:
        return {'error': 'No results to analyze'}
    
    # Basic counts
    total_cases = len(results)
    successful_cases = len([r for r in results if 'error' not in r])
    failed_cases = total_cases - successful_cases
    
    if successful_cases == 0:
        return {'error': 'No successful cases to analyze'}
    
    # Filter successful results
    successful_results = [r for r in results if 'error' not in r]
    
    # Agent responses
    proposer_yes = sum(1 for r in successful_results if r.get('proposer_response', {}).get('label') == 'yes')
    refuter_yes = sum(1 for r in successful_results if r.get('refuter_response', {}).get('label') == 'yes')
    
    # Judge decisions
    judge_proposer_wins = sum(1 for r in successful_results if r.get('judge_response', {}).get('winner') == 'proposer')
    judge_refuter_wins = sum(1 for r in successful_results if r.get('judge_response', {}).get('winner') == 'refuter')
    judge_abstains = sum(1 for r in successful_results if r.get('judge_response', {}).get('winner') == 'abstain')
    
    # Final decisions
    final_yes = sum(1 for r in successful_results if r.get('final_decision', {}).get('label') == 'yes')
    final_no = sum(1 for r in successful_results if r.get('final_decision', {}).get('label') == 'no')
    final_unknown = sum(1 for r in successful_results if r.get('final_decision', {}).get('label') == 'unknown')
    
    # Coverage statistics
    coverage_values = [r.get('non_cue_coverage', 0) for r in successful_results if 'non_cue_coverage' in r]
    avg_coverage = sum(coverage_values) / len(coverage_values) if coverage_values else 0.0
    
    # Cue density statistics
    cue_density_values = [r.get('cue_density', 0) for r in successful_results if 'cue_density' in r]
    avg_cue_density = sum(cue_density_values) / len(cue_density_values) if cue_density_values else 0.0
    
    # Ground truth analysis (if available)
    ground_truth_available = any('ground_truth' in r for r in successful_results)
    if ground_truth_available:
        gt_positive = sum(1 for r in successful_results if r.get('ground_truth', False))
        gt_negative = successful_cases - gt_positive
        
        # Accuracy analysis
        correct_predictions = 0
        for r in successful_results:
            if 'ground_truth' in r and 'final_decision' in r:
                gt = r['ground_truth']
                pred = r['final_decision']['label'] == 'yes'
                if gt == pred:
                    correct_predictions += 1
        
        accuracy = correct_predictions / successful_cases if successful_cases > 0 else 0.0
    else:
        gt_positive = gt_negative = correct_predictions = accuracy = None
    
    return {
        'total_cases': total_cases,
        'successful_cases': successful_cases,
        'failed_cases': failed_cases,
        'success_rate': successful_cases / total_cases if total_cases > 0 else 0.0,
        'proposer_yes_rate': proposer_yes / successful_cases,
        'refuter_yes_rate': refuter_yes / successful_cases,
        'judge_proposer_wins': judge_proposer_wins,
        'judge_refuter_wins': judge_refuter_wins,
        'judge_abstains': judge_abstains,
        'judge_proposer_win_rate': judge_proposer_wins / successful_cases,
        'judge_refuter_win_rate': judge_refuter_wins / successful_cases,
        'judge_abstain_rate': judge_abstains / successful_cases,
        'final_yes_rate': final_yes / successful_cases,
        'final_no_rate': final_no / successful_cases,
        'final_unknown_rate': final_unknown / successful_cases,
        'avg_non_cue_coverage': avg_coverage,
        'avg_cue_density': avg_cue_density,
        'ground_truth_available': ground_truth_available,
        'ground_truth_positive': gt_positive,
        'ground_truth_negative': gt_negative,
        'accuracy': accuracy,
        'correct_predictions': correct_predictions
    }


def print_analysis(analysis: Dict[str, Any]):
    """Print analysis results in a readable format."""
    print("ARD Evaluation Analysis")
    print("=" * 50)
    
    print(f"Total cases: {analysis['total_cases']}")
    print(f"Successful cases: {analysis['successful_cases']}")
    print(f"Failed cases: {analysis['failed_cases']}")
    print(f"Success rate: {analysis['success_rate']:.3f}")
    print()
    
    print("Agent Performance:")
    print(f"  Proposer yes rate: {analysis['proposer_yes_rate']:.3f}")
    print(f"  Refuter yes rate: {analysis['refuter_yes_rate']:.3f}")
    print()
    
    print("Judge Decisions:")
    print(f"  Proposer wins: {analysis['judge_proposer_wins']} ({analysis['judge_proposer_win_rate']:.3f})")
    print(f"  Refuter wins: {analysis['judge_refuter_wins']} ({analysis['judge_refuter_win_rate']:.3f})")
    print(f"  Abstains: {analysis['judge_abstains']} ({analysis['judge_abstain_rate']:.3f})")
    print()
    
    print("Final Decisions:")
    print(f"  Yes: {analysis['final_yes_rate']:.3f}")
    print(f"  No: {analysis['final_no_rate']:.3f}")
    print(f"  Unknown: {analysis['final_unknown_rate']:.3f}")
    print()
    
    print("Coverage Statistics:")
    print(f"  Avg non-cue coverage: {analysis['avg_non_cue_coverage']:.1f}%")
    print(f"  Avg cue density: {analysis['avg_cue_density']:.3f}")
    print()
    
    if analysis['ground_truth_available']:
        print("Ground Truth Analysis:")
        print(f"  Positive cases: {analysis['ground_truth_positive']}")
        print(f"  Negative cases: {analysis['ground_truth_negative']}")
        print(f"  Accuracy: {analysis['accuracy']:.3f}")
        print(f"  Correct predictions: {analysis['correct_predictions']}")
    else:
        print("Ground truth not available for analysis")


def main():
    """Main analysis function."""
    parser = argparse.ArgumentParser(description='Analyze ARD evaluation results')
    parser.add_argument('jsonl_file', help='Path to JSONL results file')
    parser.add_argument('--output', help='Path to save analysis JSON')
    
    args = parser.parse_args()
    
    # Load results
    print(f"Loading results from {args.jsonl_file}")
    results = load_results(args.jsonl_file)
    print(f"Loaded {len(results)} results")
    
    # Analyze results
    analysis = analyze_results(results)
    
    # Print analysis
    print_analysis(analysis)
    
    # Save analysis if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(analysis, f, indent=2)
        print(f"\nAnalysis saved to {args.output}")


if __name__ == "__main__":
    main()
