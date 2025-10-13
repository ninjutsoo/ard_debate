#!/usr/bin/env python3
"""
Run ARD evaluation with real LLM providers.

This script runs the ARD debate system on a larger dataset using
actual LLM providers (HuggingFace or OpenAI).
"""

import sys
import os
import logging
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from orchestrator import ARDOrchestrator

# Import providers from shortcut_eval
sys.path.append("/home/amin/Dropbox/code/SDOH/shortcut_eval/src")
from sdoh_shortcuts.shortcuts.providers import MockProvider, HuggingFaceProvider, OpenAIProvider


def setup_logging(level=logging.INFO):
    """Setup logging configuration."""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('/home/amin/Dropbox/code/SDOH/ard_debate/ard_evaluation.log')
        ]
    )


def get_provider(provider_name: str, model_name: str = None):
    """Get LLM provider based on name."""
    if provider_name.lower() == 'mock':
        return MockProvider()
    elif provider_name.lower() == 'huggingface':
        if not model_name:
            model_name = "mistralai/Mistral-7B-Instruct-v0.2"
        return HuggingFaceProvider(model_name=model_name)
    elif provider_name.lower() == 'openai':
        if not model_name:
            model_name = "gpt-3.5-turbo"
        return OpenAIProvider(model_name=model_name)
    else:
        raise ValueError(f"Unknown provider: {provider_name}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Run ARD evaluation')
    parser.add_argument('--target-category', default='behavior_tobacco',
                       help='Target SBDH category')
    parser.add_argument('--n-cases', type=int, default=100,
                       help='Number of cases to evaluate')
    parser.add_argument('--provider', default='mock',
                       choices=['mock', 'huggingface', 'openai'],
                       help='LLM provider to use')
    parser.add_argument('--model', default=None,
                       help='Model name for the provider')
    parser.add_argument('--use-flip-cases', action='store_true',
                       help='Prioritize flip cases')
    parser.add_argument('--min-cue-density', type=float, default=0.1,
                       help='Minimum cue density for case selection')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(getattr(logging, args.log_level))
    logger = logging.getLogger(__name__)
    
    logger.info("Starting ARD evaluation")
    logger.info(f"Target category: {args.target_category}")
    logger.info(f"Number of cases: {args.n_cases}")
    logger.info(f"Provider: {args.provider}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Use flip cases: {args.use_flip_cases}")
    logger.info(f"Min cue density: {args.min_cue_density}")
    
    try:
        # Get provider
        provider = get_provider(args.provider, args.model)
        logger.info(f"Using provider: {provider.get_provider_info()}")
        
        # Initialize orchestrator
        orchestrator = ARDOrchestrator(provider)
        
        # Run evaluation
        logger.info("Starting batch evaluation...")
        results = orchestrator.run_batch_evaluation(
            target_category=args.target_category,
            n_cases=args.n_cases,
            use_flip_cases=args.use_flip_cases,
            min_cue_density=args.min_cue_density
        )
        
        # Print summary
        logger.info("Evaluation completed!")
        logger.info(f"Total cases: {results['total_cases']}")
        logger.info(f"Successful: {results['successful_cases']}")
        logger.info(f"Failed: {results['failed_cases']}")
        
        if results['summary_stats']:
            stats = results['summary_stats']
            logger.info("Summary statistics:")
            logger.info(f"  Proposer yes rate: {stats.get('proposer_yes_rate', 0):.3f}")
            logger.info(f"  Refuter yes rate: {stats.get('refuter_yes_rate', 0):.3f}")
            logger.info(f"  Judge proposer wins: {stats.get('judge_proposer_wins', 0)}")
            logger.info(f"  Judge refuter wins: {stats.get('judge_refuter_wins', 0)}")
            logger.info(f"  Judge abstains: {stats.get('judge_abstains', 0)}")
            logger.info(f"  Final yes rate: {stats.get('final_yes_rate', 0):.3f}")
            logger.info(f"  Final no rate: {stats.get('final_no_rate', 0):.3f}")
            logger.info(f"  Final unknown rate: {stats.get('final_unknown_rate', 0):.3f}")
            logger.info(f"  Avg non-cue coverage: {stats.get('avg_non_cue_coverage', 0):.1f}%")
        
        logger.info("ARD evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in ARD evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
