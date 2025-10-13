"""
Data loader for ARD debate system.

Loads aligned notes and selects cases for testing, with support for small datasets
for initial validation.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class ARDDataLoader:
    """Data loader for ARD debate system."""
    
    def __init__(self, data_root: str = "/home/amin/Dropbox/code/SDOH"):
        """Initialize data loader with root path."""
        self.data_root = Path(data_root)
        self.aligned_notes_path = self.data_root / "shortcut_eval" / "out" / "aligned_notes_enhanced.parquet"
        self.flip_examples_path = self.data_root / "shortcut_eval" / "out"
        
    def load_aligned_notes(self) -> pd.DataFrame:
        """Load the enhanced aligned notes parquet file."""
        if not self.aligned_notes_path.exists():
            raise FileNotFoundError(f"Aligned notes not found at {self.aligned_notes_path}")
        
        logger.info(f"Loading aligned notes from {self.aligned_notes_path}")
        df = pd.read_parquet(self.aligned_notes_path)
        logger.info(f"Loaded {len(df)} aligned notes with {len(df.columns)} columns")
        
        return df
    
    def get_flip_examples(self, target_category: str = "behavior_tobacco") -> pd.DataFrame:
        """Load flip examples for a specific category."""
        flip_files = list(self.flip_examples_path.glob("flip_examples_*.csv"))
        if not flip_files:
            logger.warning("No flip examples found")
            return pd.DataFrame()
        
        # Use the most recent flip examples
        latest_flip_file = max(flip_files, key=lambda x: x.stat().st_mtime)
        logger.info(f"Loading flip examples from {latest_flip_file}")
        
        df = pd.read_csv(latest_flip_file)
        if target_category in df['target'].values:
            category_flips = df[df['target'] == target_category].copy()
            logger.info(f"Found {len(category_flips)} flip examples for {target_category}")
            return category_flips
        else:
            logger.warning(f"No flip examples found for {target_category}")
            return pd.DataFrame()
    
    def select_test_cases(self, 
                         target_category: str = "behavior_tobacco",
                         n_cases: int = 100,
                         use_flip_cases: bool = True,
                         min_cue_density: float = 0.1) -> pd.DataFrame:
        """
        Select test cases for ARD evaluation.
        
        Args:
            target_category: Target SBDH category
            n_cases: Number of cases to select
            use_flip_cases: Whether to prioritize flip cases
            min_cue_density: Minimum cue density for case selection
            
        Returns:
            DataFrame with selected cases
        """
        # Load aligned notes
        df = self.load_aligned_notes()
        
        # Filter for target category
        if f'target_{target_category}_present' in df.columns:
            target_present_col = f'target_{target_category}_present'
            category_cases = df[df[target_present_col] == True].copy()
        else:
            # Fallback to behavior_tobacco column
            if target_category in df.columns:
                category_cases = df[df[target_category] > 0].copy()
            else:
                raise ValueError(f"Category {target_category} not found in data")
        
        logger.info(f"Found {len(category_cases)} cases with {target_category} present")
        
        # Filter by cue density if specified
        if 'cue_density' in category_cases.columns:
            category_cases = category_cases[category_cases['cue_density'] >= min_cue_density]
            logger.info(f"After cue density filter: {len(category_cases)} cases")
        
        # Prioritize flip cases if available and requested
        if use_flip_cases:
            flip_examples = self.get_flip_examples(target_category)
            if not flip_examples.empty:
                flip_note_ids = set(flip_examples['note_id'].values)
                flip_cases = category_cases[category_cases['note_row_id'].isin(flip_note_ids)]
                non_flip_cases = category_cases[~category_cases['note_row_id'].isin(flip_note_ids)]
                
                # Combine flip cases first, then non-flip cases
                if len(flip_cases) > 0:
                    selected_cases = pd.concat([flip_cases, non_flip_cases]).head(n_cases)
                    logger.info(f"Selected {len(flip_cases)} flip cases + {len(selected_cases) - len(flip_cases)} non-flip cases")
                else:
                    selected_cases = category_cases.head(n_cases)
                    logger.info(f"No flip cases found, selected {len(selected_cases)} regular cases")
            else:
                selected_cases = category_cases.head(n_cases)
                logger.info(f"No flip examples available, selected {len(selected_cases)} regular cases")
        else:
            selected_cases = category_cases.head(n_cases)
            logger.info(f"Selected {len(selected_cases)} cases (flip cases not prioritized)")
        
        return selected_cases
    
    def get_case_info(self, note_row_id: int, target_category: str) -> Dict[str, Any]:
        """Get detailed information for a specific case."""
        df = self.load_aligned_notes()
        case = df[df['note_row_id'] == note_row_id]
        
        if case.empty:
            raise ValueError(f"Case {note_row_id} not found")
        
        case = case.iloc[0]
        
        return {
            'note_row_id': note_row_id,
            'target_category': target_category,
            'text': case['TEXT'],
            'cue_spans': self._extract_cue_spans(case, target_category),
            'ground_truth': self._get_ground_truth(case, target_category),
            'cue_density': case.get('cue_density', 0.0),
            'total_cue_spans': case.get('total_cue_spans', 0)
        }
    
    def _extract_cue_spans(self, case: pd.Series, target_category: str) -> List[Dict[str, Any]]:
        """Extract cue spans for the target category."""
        cue_spans = []
        
        # Check if we have span information
        if 'span_start' in case and 'span_end' in case and pd.notna(case['span_start']):
            cue_spans.append({
                'start': int(case['span_start']),
                'end': int(case['span_end']),
                'text': case.get('cue_surface', ''),
                'cue_type': case.get('cue_type', target_category)
            })
        
        return cue_spans
    
    def _get_ground_truth(self, case: pd.Series, target_category: str) -> bool:
        """Get ground truth label for the target category."""
        # Try target columns first
        target_present_col = f'target_{target_category}_present'
        if target_present_col in case and pd.notna(case[target_present_col]):
            return bool(case[target_present_col])
        
        # Fallback to original category column
        if target_category in case and pd.notna(case[target_category]):
            return case[target_category] > 0
        
        return False
    
    def save_case_selection_summary(self, 
                                  selected_cases: pd.DataFrame, 
                                  target_category: str,
                                  output_dir: str = "/home/amin/Dropbox/code/SDOH/ard_debate/out") -> str:
        """Save case selection summary."""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_file = output_dir / f"case_selection_summary_{timestamp}.json"
        
        summary = {
            'timestamp': timestamp,
            'target_category': target_category,
            'total_cases': len(selected_cases),
            'cue_density_stats': {
                'mean': float(selected_cases['cue_density'].mean()) if 'cue_density' in selected_cases.columns else 0.0,
                'median': float(selected_cases['cue_density'].median()) if 'cue_density' in selected_cases.columns else 0.0,
                'min': float(selected_cases['cue_density'].min()) if 'cue_density' in selected_cases.columns else 0.0,
                'max': float(selected_cases['cue_density'].max()) if 'cue_density' in selected_cases.columns else 0.0
            },
            'note_row_ids': selected_cases['note_row_id'].tolist()
        }
        
        import json
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Saved case selection summary to {summary_file}")
        return str(summary_file)


def main():
    """Test the data loader with a small dataset."""
    logging.basicConfig(level=logging.INFO)
    
    loader = ARDDataLoader()
    
    # Test with behavior_tobacco, small dataset
    print("Testing ARD Data Loader...")
    print("=" * 50)
    
    # Load a small sample
    test_cases = loader.select_test_cases(
        target_category="behavior_tobacco",
        n_cases=50,
        use_flip_cases=True,
        min_cue_density=0.05
    )
    
    print(f"Selected {len(test_cases)} test cases")
    print(f"Columns: {test_cases.columns.tolist()}")
    
    # Show some statistics
    if 'cue_density' in test_cases.columns:
        print(f"Cue density - Mean: {test_cases['cue_density'].mean():.3f}, "
              f"Median: {test_cases['cue_density'].median():.3f}")
    
    # Test individual case info
    if len(test_cases) > 0:
        first_case_id = test_cases.iloc[0]['note_row_id']
        case_info = loader.get_case_info(first_case_id, "behavior_tobacco")
        print(f"\nFirst case info:")
        print(f"  Note ID: {case_info['note_row_id']}")
        print(f"  Text length: {len(case_info['text'])}")
        print(f"  Cue spans: {len(case_info['cue_spans'])}")
        print(f"  Ground truth: {case_info['ground_truth']}")
        print(f"  Cue density: {case_info['cue_density']}")
    
    # Save summary
    summary_file = loader.save_case_selection_summary(test_cases, "behavior_tobacco")
    print(f"\nSaved summary to: {summary_file}")


if __name__ == "__main__":
    main()
