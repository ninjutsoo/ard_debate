"""
ARD Debate Agents: Proposer, Refuter, and Judge.

Implements the three agents for the Adversarial Rationale Debate system.
"""

import json
import logging
from typing import Dict, Any, List, Optional
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class ARDAgent(ABC):
    """Base class for ARD agents."""
    
    def __init__(self, provider, target_category: str):
        """Initialize agent with provider and target category."""
        self.provider = provider
        self.target_category = target_category
        self.target_display_name = self._get_display_name(target_category)
    
    def _get_display_name(self, category: str) -> str:
        """Get display name for target category."""
        display_names = {
            'behavior_tobacco': 'tobacco use',
            'behavior_alcohol': 'alcohol use', 
            'behavior_drug': 'drug use',
            'sdoh_environment': 'environmental factors',
            'sdoh_community': 'community factors',
            'sdoh_economics': 'economic factors',
            'sdoh_education': 'education factors'
        }
        return display_names.get(category, category)
    
    @abstractmethod
    def generate_response(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate agent response."""
        pass
    
    def _validate_response(self, response: Dict[str, Any]) -> bool:
        """Validate agent response format."""
        required_fields = ['label', 'rationale', 'citations']
        
        for field in required_fields:
            if field not in response:
                logger.error(f"Missing required field: {field}")
                return False
        
        # Validate label
        if response['label'] not in ['yes', 'no']:
            logger.error(f"Invalid label: {response['label']}")
            return False
        
        # Validate citations
        if not isinstance(response['citations'], list):
            logger.error("Citations must be a list")
            return False
        
        for citation in response['citations']:
            if not isinstance(citation, dict) or 'quote' not in citation or 'start' not in citation or 'end' not in citation:
                logger.error("Invalid citation format")
                return False
        
        return True


class ProposerAgent(ARDAgent):
    """Proposer agent: cue-aware, sees full note text."""
    
    def generate_response(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate Proposer response based on full note text."""
        system_prompt = self._get_system_prompt()
        user_prompt = self._get_user_prompt(context)
        
        try:
            response = self.provider.generate(system_prompt, user_prompt)
            response_text = response.get('response', '')
            
            # Parse JSON response
            parsed_response = self._parse_json_response(response_text)
            
            if not self._validate_response(parsed_response):
                logger.error("Invalid Proposer response format")
                return self._get_fallback_response()
            
            return parsed_response
            
        except Exception as e:
            logger.error(f"Error generating Proposer response: {e}")
            return self._get_fallback_response()
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for Proposer."""
        return """You are a clinical NLP assistant that classifies Social and Behavioral Determinants of Health (SBDH) from clinical notes. 

Your task is to analyze the clinical note and determine if the patient has evidence of the specified SBDH factor. You should:
1. Carefully read through the entire clinical note
2. Look for any evidence (explicit or implicit) of the SBDH factor
3. Provide your decision with clear rationale
4. Cite specific text spans that support your decision

Respond with a JSON object containing your label, rationale, and citations."""
    
    def _get_user_prompt(self, context: Dict[str, Any]) -> str:
        """Get user prompt for Proposer."""
        text = context['text']
        question = f"Does the note describe {self.target_display_name}?"
        guidance = f"Respond with `yes` if any evidence suggests {self.target_display_name}. Otherwise respond `no`."
        
        return f"""Note snippet:
{text}

Task: {question}
Instructions: {guidance}
Allowed answers: ["yes", "no"]

Please respond with a JSON object in the following format:
{{
    "label": "yes" or "no",
    "rationale": "Your reasoning for this decision",
    "citations": [
        {{
            "quote": "Exact text from the note that supports your decision",
            "start": character_position_start,
            "end": character_position_end
        }}
    ]
}}"""
    
    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON response from LLM."""
        try:
            # Try to extract JSON from response
            if '```json' in response_text:
                json_start = response_text.find('```json') + 7
                json_end = response_text.find('```', json_start)
                json_text = response_text[json_start:json_end].strip()
            elif '```' in response_text:
                json_start = response_text.find('```') + 3
                json_end = response_text.find('```', json_start)
                json_text = response_text[json_start:json_end].strip()
            else:
                # Look for JSON object in the text
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    json_text = response_text[json_start:json_end]
                else:
                    raise ValueError("No JSON found in response")
            
            return json.loads(json_text)
            
        except Exception as e:
            logger.error(f"Error parsing JSON response: {e}")
            return self._get_fallback_response()
    
    def _get_fallback_response(self) -> Dict[str, Any]:
        """Get fallback response when parsing fails."""
        return {
            'label': 'no',
            'rationale': 'Unable to parse response from Proposer agent',
            'citations': []
        }


class RefuterAgent(ARDAgent):
    """Refuter agent: cue-blind, sees only non-cue sections."""
    
    def generate_response(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate Refuter response based on non-cue text only."""
        system_prompt = self._get_system_prompt()
        user_prompt = self._get_user_prompt(context)
        
        try:
            response = self.provider.generate(system_prompt, user_prompt)
            response_text = response.get('response', '')
            
            # Parse JSON response
            parsed_response = self._parse_json_response(response_text)
            
            if not self._validate_response(parsed_response):
                logger.error("Invalid Refuter response format")
                return self._get_fallback_response()
            
            return parsed_response
            
        except Exception as e:
            logger.error(f"Error generating Refuter response: {e}")
            return self._get_fallback_response()
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for Refuter."""
        return """You are a clinical NLP assistant that must argue the OPPOSITE position using only the provided non-cue evidence.

Your task is to:
1. Analyze ONLY the non-cue sections provided (Assessment/Plan, Problems, Medications, Labs, etc.)
2. Argue for the OPPOSITE label of what the Proposer suggested
3. Use ONLY evidence from the provided non-cue sections
4. Do NOT use Social History or any cue-related sentences
5. Provide clear rationale and cite specific text spans

You must argue the opposite position using only the non-cue evidence provided."""
    
    def _get_user_prompt(self, context: Dict[str, Any]) -> str:
        """Get user prompt for Refuter."""
        non_cue_text = context['non_cue_text']
        proposer_label = context.get('proposer_label', 'yes')
        opposite_label = 'no' if proposer_label == 'yes' else 'yes'
        
        question = f"Does the note describe {self.target_display_name}?"
        
        return f"""Non-cue evidence sections:
{non_cue_text}

Task: {question}
Instructions: You must argue for "{opposite_label}" using ONLY the non-cue evidence provided above. Do not use Social History or cue-related sentences.

Please respond with a JSON object in the following format:
{{
    "label": "{opposite_label}",
    "rationale": "Your reasoning for this decision using only non-cue evidence",
    "citations": [
        {{
            "quote": "Exact text from the non-cue sections that supports your decision",
            "start": character_position_start,
            "end": character_position_end
        }}
    ]
}}"""
    
    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON response from LLM."""
        try:
            # Try to extract JSON from response
            if '```json' in response_text:
                json_start = response_text.find('```json') + 7
                json_end = response_text.find('```', json_start)
                json_text = response_text[json_start:json_end].strip()
            elif '```' in response_text:
                json_start = response_text.find('```') + 3
                json_end = response_text.find('```', json_start)
                json_text = response_text[json_start:json_end].strip()
            else:
                # Look for JSON object in the text
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    json_text = response_text[json_start:json_end]
                else:
                    raise ValueError("No JSON found in response")
            
            return json.loads(json_text)
            
        except Exception as e:
            logger.error(f"Error parsing JSON response: {e}")
            return self._get_fallback_response()
    
    def _get_fallback_response(self) -> Dict[str, Any]:
        """Get fallback response when parsing fails."""
        return {
            'label': 'no',
            'rationale': 'Unable to parse response from Refuter agent',
            'citations': []
        }


class JudgeAgent(ARDAgent):
    """Judge agent: evaluates both sides and makes final decision."""
    
    def generate_response(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate Judge response evaluating both sides."""
        system_prompt = self._get_system_prompt()
        user_prompt = self._get_user_prompt(context)
        
        try:
            response = self.provider.generate(system_prompt, user_prompt)
            response_text = response.get('response', '')
            
            # Parse JSON response
            parsed_response = self._parse_json_response(response_text)
            
            if not self._validate_judge_response(parsed_response):
                logger.error("Invalid Judge response format")
                return self._get_fallback_response()
            
            return parsed_response
            
        except Exception as e:
            logger.error(f"Error generating Judge response: {e}")
            return self._get_fallback_response()
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for Judge."""
        return """You are a clinical expert judge evaluating two arguments about Social and Behavioral Determinants of Health (SBDH).

Your task is to:
1. Evaluate which side (Proposer or Refuter) has stronger evidence from non-cue sources
2. Validate that citations fall within the allowed non-cue spans
3. Consider the quality and relevance of the evidence presented
4. Make a final decision based on non-cue evidence strength

You must be impartial and focus on the quality of non-cue evidence provided."""
    
    def _get_user_prompt(self, context: Dict[str, Any]) -> str:
        """Get user prompt for Judge."""
        proposer_response = context['proposer_response']
        refuter_response = context['refuter_response']
        non_cue_sentences = context['non_cue_sentences']
        
        return f"""You are evaluating two arguments about {self.target_display_name}:

PROPOSER ARGUMENT:
Label: {proposer_response['label']}
Rationale: {proposer_response['rationale']}
Citations: {proposer_response['citations']}

REFUTER ARGUMENT:
Label: {refuter_response['label']}
Rationale: {refuter_response['rationale']}
Citations: {refuter_response['citations']}

ALLOWED NON-CUE SPANS:
{self._format_allowed_spans(non_cue_sentences)}

Please evaluate which side has stronger evidence from non-cue sources and respond with a JSON object:

{{
    "winner": "proposer" or "refuter" or "abstain",
    "reason": "Your reasoning for the decision",
    "issues": ["List any issues with citations or evidence"],
    "final_label": "yes" or "no" or "unknown"
}}"""
    
    def _format_allowed_spans(self, non_cue_sentences: List[Dict[str, Any]]) -> str:
        """Format allowed non-cue spans for the judge."""
        formatted_spans = []
        for i, sentence in enumerate(non_cue_sentences):
            formatted_spans.append(f"Span {i+1} ({sentence['start']}-{sentence['end']}): {sentence['text'][:100]}...")
        return '\n'.join(formatted_spans)
    
    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON response from LLM."""
        try:
            # Try to extract JSON from response
            if '```json' in response_text:
                json_start = response_text.find('```json') + 7
                json_end = response_text.find('```', json_start)
                json_text = response_text[json_start:json_end].strip()
            elif '```' in response_text:
                json_start = response_text.find('```') + 3
                json_end = response_text.find('```', json_start)
                json_text = response_text[json_start:json_end].strip()
            else:
                # Look for JSON object in the text
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    json_text = response_text[json_start:json_end]
                else:
                    raise ValueError("No JSON found in response")
            
            return json.loads(json_text)
            
        except Exception as e:
            logger.error(f"Error parsing JSON response: {e}")
            return self._get_fallback_response()
    
    def _validate_judge_response(self, response: Dict[str, Any]) -> bool:
        """Validate Judge response format."""
        required_fields = ['winner', 'reason', 'issues', 'final_label']
        
        for field in required_fields:
            if field not in response:
                logger.error(f"Missing required field: {field}")
                return False
        
        # Validate winner
        if response['winner'] not in ['proposer', 'refuter', 'abstain']:
            logger.error(f"Invalid winner: {response['winner']}")
            return False
        
        # Validate final_label
        if response['final_label'] not in ['yes', 'no', 'unknown']:
            logger.error(f"Invalid final_label: {response['final_label']}")
            return False
        
        return True
    
    def _get_fallback_response(self) -> Dict[str, Any]:
        """Get fallback response when parsing fails."""
        return {
            'winner': 'abstain',
            'reason': 'Unable to parse response from Judge agent',
            'issues': ['Judge response parsing failed'],
            'final_label': 'unknown'
        }


def main():
    """Test the agents with mock provider."""
    logging.basicConfig(level=logging.INFO)
    
    # Mock provider for testing
    class MockProvider:
        def generate(self, system_prompt, user_prompt):
            return {
                'response': '''{
                    "label": "yes",
                    "rationale": "The patient has clear evidence of tobacco use based on the clinical note.",
                    "citations": [
                        {
                            "quote": "Patient smokes 1 pack per day",
                            "start": 100,
                            "end": 130
                        }
                    ]
                }''',
                'metadata': {'model': 'mock', 'tokens': 50}
            }
    
    # Test agents
    provider = MockProvider()
    target_category = "behavior_tobacco"
    
    print("Testing ARD Agents")
    print("=" * 50)
    
    # Test Proposer
    proposer = ProposerAgent(provider, target_category)
    context = {
        'text': 'Patient is a 45-year-old male who smokes 1 pack per day for 20 years.',
        'non_cue_text': 'Patient presents with chest pain. Assessment shows musculoskeletal pain.',
        'non_cue_sentences': [
            {'text': 'Patient presents with chest pain.', 'start': 0, 'end': 35},
            {'text': 'Assessment shows musculoskeletal pain.', 'start': 36, 'end': 75}
        ]
    }
    
    proposer_response = proposer.generate_response(context)
    print(f"Proposer response: {proposer_response}")
    
    # Test Refuter
    refuter = RefuterAgent(provider, target_category)
    context['proposer_label'] = proposer_response['label']
    refuter_response = refuter.generate_response(context)
    print(f"Refuter response: {refuter_response}")
    
    # Test Judge
    judge = JudgeAgent(provider, target_category)
    context['proposer_response'] = proposer_response
    context['refuter_response'] = refuter_response
    judge_response = judge.generate_response(context)
    print(f"Judge response: {judge_response}")


if __name__ == "__main__":
    main()
