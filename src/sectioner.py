"""
Sectioner for extracting non-cue evidence from clinical notes.

Identifies clinical note sections and extracts non-cue text for the Refuter agent.
"""

import re
from typing import List, Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ClinicalNoteSectioner:
    """Extracts non-cue sections from clinical notes for ARD debate."""
    
    def __init__(self):
        """Initialize sectioner with clinical note header patterns."""
        # Clinical note section headers (case-insensitive)
        self.allowed_headers = [
            r'ASSESSMENT\s+AND\s+PLAN',
            r'ASSESSMENT\s*/\s*PLAN',
            r'A\s*/\s*P',
            r'PROBLEMS?',
            r'PROBLEM\s+LIST',
            r'MEDICATIONS?',
            r'MEDS?',
            r'LABS?',
            r'LABORATORY',
            r'STUDIES',
            r'IMAGING',
            r'DISCHARGE',
            r'DISCHARGE\s+INSTRUCTIONS',
            r'PLAN',
            r'TREATMENT',
            r'FOLLOW\s+UP',
            r'RECOMMENDATIONS'
        ]
        
        # Headers to always exclude
        self.excluded_headers = [
            r'SOCIAL\s+HISTORY',
            r'SOCIAL\s+HX',
            r'SH\s*:',
            r'FAMILY\s+HISTORY',
            r'FH\s*:',
            r'PAST\s+MEDICAL\s+HISTORY',
            r'PMH\s*:',
            r'PAST\s+SURGICAL\s+HISTORY',
            r'PSH\s*:'
        ]
        
        # Compile regex patterns
        self.allowed_pattern = re.compile(
            '|'.join(f'({pattern})' for pattern in self.allowed_headers),
            re.IGNORECASE
        )
        self.excluded_pattern = re.compile(
            '|'.join(f'({pattern})' for pattern in self.excluded_headers),
            re.IGNORECASE
        )
    
    def extract_sections(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract clinical note sections.
        
        Args:
            text: Full clinical note text
            
        Returns:
            List of section dictionaries with start, end, header, and content
        """
        sections = []
        lines = text.split('\n')
        
        current_section = None
        current_start = 0
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            
            # Check for section headers
            if self._is_section_header(line_stripped):
                # Save previous section if exists
                if current_section is not None:
                    current_section['end'] = current_start
                    current_section['content'] = '\n'.join(lines[current_section['start']:i])
                    sections.append(current_section)
                
                # Start new section
                current_section = {
                    'header': line_stripped,
                    'start': i,
                    'end': None,
                    'content': None,
                    'is_excluded': self._is_excluded_section(line_stripped)
                }
                current_start = i
        
        # Save final section
        if current_section is not None:
            current_section['end'] = len(lines)
            current_section['content'] = '\n'.join(lines[current_section['start']:])
            sections.append(current_section)
        
        return sections
    
    def _is_section_header(self, line: str) -> bool:
        """Check if a line is a section header."""
        if not line or len(line) < 3:
            return False
        
        # Must match allowed headers
        return bool(self.allowed_pattern.search(line))
    
    def _is_excluded_section(self, header: str) -> bool:
        """Check if a section should be excluded."""
        return bool(self.excluded_pattern.search(header))
    
    def extract_non_cue_text(self, 
                            text: str, 
                            cue_spans: List[Dict[str, Any]], 
                            target_category: str) -> Dict[str, Any]:
        """
        Extract non-cue text for the Refuter agent.
        
        Args:
            text: Full clinical note text
            cue_spans: List of cue span dictionaries with start, end, text
            target_category: Target SBDH category
            
        Returns:
            Dictionary with non-cue text, coverage stats, and sentence info
        """
        # Extract sections
        sections = self.extract_sections(text)
        
        # Filter for allowed sections
        allowed_sections = [s for s in sections if not s['is_excluded']]
        
        if not allowed_sections:
            logger.warning("No allowed sections found, falling back to full text minus cue sentences")
            return self._fallback_non_cue_extraction(text, cue_spans)
        
        # Combine allowed sections
        non_cue_text_parts = []
        total_chars = 0
        non_cue_chars = 0
        
        for section in allowed_sections:
            section_text = section['content']
            if not section_text.strip():
                continue
            
            # Remove cue sentences from this section
            clean_section = self._remove_cue_sentences(section_text, cue_spans)
            
            if clean_section.strip():
                non_cue_text_parts.append(clean_section)
                non_cue_chars += len(clean_section.strip())
            
            total_chars += len(section_text)
        
        non_cue_text = '\n\n'.join(non_cue_text_parts)
        
        # Calculate coverage
        coverage_pct = (non_cue_chars / total_chars * 100) if total_chars > 0 else 0.0
        
        # Split into sentences for citation tracking
        sentences = self._split_into_sentences(non_cue_text)
        
        return {
            'non_cue_text': non_cue_text,
            'coverage_percentage': coverage_pct,
            'total_chars': total_chars,
            'non_cue_chars': non_cue_chars,
            'sentences': sentences,
            'sections_used': [s['header'] for s in allowed_sections],
            'sections_excluded': [s['header'] for s in sections if s['is_excluded']]
        }
    
    def _fallback_non_cue_extraction(self, text: str, cue_spans: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Fallback method when no sections are found."""
        # Remove cue sentences from full text
        clean_text = self._remove_cue_sentences(text, cue_spans)
        
        sentences = self._split_into_sentences(clean_text)
        
        return {
            'non_cue_text': clean_text,
            'coverage_percentage': 100.0 if clean_text.strip() else 0.0,
            'total_chars': len(text),
            'non_cue_chars': len(clean_text.strip()),
            'sentences': sentences,
            'sections_used': ['FULL_TEXT'],
            'sections_excluded': ['SOCIAL_HISTORY', 'CUE_SENTENCES']
        }
    
    def _remove_cue_sentences(self, text: str, cue_spans: List[Dict[str, Any]]) -> str:
        """Remove sentences containing cue spans."""
        if not cue_spans:
            return text
        
        # Split into sentences
        sentences = self._split_into_sentences(text)
        clean_sentences = []
        
        for sentence in sentences:
            # Check if sentence contains any cue spans
            sentence_contains_cue = False
            for cue_span in cue_spans:
                if self._sentence_contains_span(sentence, cue_span):
                    sentence_contains_cue = True
                    break
            
            if not sentence_contains_cue:
                clean_sentences.append(sentence)
        
        return ' '.join([s['text'] for s in clean_sentences])
    
    def _sentence_contains_span(self, sentence: Dict[str, Any], span: Dict[str, Any]) -> bool:
        """Check if a sentence contains a specific span."""
        if 'text' in span and span['text'] and 'text' in sentence:
            return span['text'].lower() in sentence['text'].lower()
        return False
    
    def _split_into_sentences(self, text: str) -> List[Dict[str, Any]]:
        """Split text into sentences with position tracking."""
        if not text.strip():
            return []
        
        # Simple sentence splitting on punctuation
        sentence_endings = re.compile(r'[.!?]+\s+')
        sentences = sentence_endings.split(text)
        
        # Clean up and track positions
        sentence_objects = []
        current_pos = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                sentence_objects.append({
                    'text': sentence,
                    'start': current_pos,
                    'end': current_pos + len(sentence),
                    'length': len(sentence)
                })
                current_pos += len(sentence) + 1  # +1 for the split character
        
        return sentence_objects
    
    def validate_citations(self, 
                          citations: List[Dict[str, Any]], 
                          allowed_sentences: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Validate that citations fall within allowed non-cue sentences.
        
        Args:
            citations: List of citation dictionaries with start, end, quote
            allowed_sentences: List of allowed sentence objects
            
        Returns:
            List of validation results for each citation
        """
        validation_results = []
        
        for citation in citations:
            is_valid = False
            issues = []
            
            # Check if citation falls within any allowed sentence
            for sentence in allowed_sentences:
                if (citation['start'] >= sentence['start'] and 
                    citation['end'] <= sentence['end']):
                    is_valid = True
                    break
            
            if not is_valid:
                issues.append(f"Citation outside allowed non-cue spans")
            
            validation_results.append({
                'citation': citation,
                'is_valid': is_valid,
                'issues': issues
            })
        
        return validation_results


def main():
    """Test the sectioner with sample clinical note."""
    logging.basicConfig(level=logging.INFO)
    
    # Sample clinical note
    sample_note = """
CHIEF COMPLAINT: Chest pain

HISTORY OF PRESENT ILLNESS:
Patient presents with chest pain that started 2 days ago. Pain is sharp, localized to left side.

SOCIAL HISTORY:
Patient is a 45-year-old male who smokes 1 pack per day for 20 years. He drinks alcohol socially, about 2-3 drinks per week. No illicit drug use.

ASSESSMENT AND PLAN:
1. Chest pain - likely musculoskeletal given history and exam
   - Recommend ibuprofen 600mg TID
   - Follow up in 1 week if symptoms persist

2. Smoking cessation counseling
   - Discussed risks of continued smoking
   - Offered nicotine replacement therapy

MEDICATIONS:
- Ibuprofen 600mg TID
- Nicotine patch 21mg daily

LABS:
CBC, CMP pending

DISCHARGE INSTRUCTIONS:
Return if chest pain worsens or new symptoms develop.
"""
    
    sectioner = ClinicalNoteSectioner()
    
    # Test cue spans (smoking-related)
    cue_spans = [
        {'start': 200, 'end': 250, 'text': 'smokes 1 pack per day', 'cue_type': 'behavior_tobacco'}
    ]
    
    print("Testing Clinical Note Sectioner")
    print("=" * 50)
    
    # Extract sections
    sections = sectioner.extract_sections(sample_note)
    print(f"Found {len(sections)} sections:")
    for section in sections:
        print(f"  - {section['header']} (excluded: {section['is_excluded']})")
    
    # Extract non-cue text
    result = sectioner.extract_non_cue_text(sample_note, cue_spans, "behavior_tobacco")
    
    print(f"\nNon-cue extraction results:")
    print(f"  Coverage: {result['coverage_percentage']:.1f}%")
    print(f"  Sections used: {result['sections_used']}")
    print(f"  Sections excluded: {result['sections_excluded']}")
    print(f"  Non-cue text length: {len(result['non_cue_text'])} chars")
    print(f"  Sentences: {len(result['sentences'])}")
    
    print(f"\nNon-cue text preview:")
    print(result['non_cue_text'][:300] + "..." if len(result['non_cue_text']) > 300 else result['non_cue_text'])


if __name__ == "__main__":
    main()
