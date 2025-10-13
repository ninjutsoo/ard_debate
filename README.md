# ARD Debate System

**Adversarial Rationale Debate (ARD)** for Social and Behavioral Determinants of Health (SBDH) classification.

## Overview

This system reduces cue reliance and false positives by pitting a cue-aware Proposer against a cue-blind Refuter, with a Judge making the final decision based on non-cue evidence. No model training required - uses 2-4 LLM calls per case.

## ✅ Current Status

### **Phase 1 Complete** - Core Implementation
- **Data Loader**: Loads aligned notes, selects test cases, handles ground truth
- **Sectioner**: Extracts non-cue evidence from clinical notes (98.2% coverage)
- **Agents**: Proposer (cue-aware), Refuter (cue-blind), Judge (impartial)
- **Orchestrator**: Coordinates end-to-end ARD debate process
- **Testing**: All components tested and validated ✅

### **Key Features**
- Non-cue evidence extraction with high coverage
- Structured JSON responses with validation
- Batch processing support
- Multiple LLM provider support (Mock, HuggingFace, OpenAI)
- Comprehensive error handling and logging

## 🚀 Usage

### Quick Test
```bash
cd ard_debate
python test_ard_small.py
```

### Run Evaluation
```bash
python run_ard_evaluation.py --target-category behavior_tobacco --n-cases 100 --provider mock
```

### Analyze Results
```bash
python analyze_results.py out/ard_predictions_*.jsonl
```

## 📁 Structure
```
ard_debate/
├── src/                    # Core implementation
├── out/                    # Results and outputs
├── config/                 # Configuration files
├── notebooks/              # Analysis notebooks
└── test_ard_small.py       # Test suite
```

## 🎯 Next Steps
- **Phase 2**: Real LLM integration and larger scale testing
- **Phase 3**: Baseline comparison and research analysis
- **Phase 4**: Performance optimization and production deployment

## 📊 Test Results
- ✅ All 5 test components passed
- ✅ Successfully processed 20 cases (100% success rate)
- ✅ High non-cue coverage (98.2%)
- ✅ Ready for larger scale evaluation

---
*See `actionplan.md` for detailed technical specifications.*
