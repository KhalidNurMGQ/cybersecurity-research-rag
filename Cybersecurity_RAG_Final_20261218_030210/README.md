# Cybersecurity Research Intelligence using RAG

## Project objective

This project investigates whether Retrieval-Augmented Generation
(RAG) improves the accuracy and trustworthiness of a large language
model answering cybersecurity research questions.

The business context is the research intelligence team of a
technology investor seeking to analyze scientific literature
and assess the reliability of generated information.

## Dataset

Source: common-pile/arxiv_abstracts_filtered

- Original dataset: 2,504,679 arXiv abstracts
- Initial keyword-matched candidates: 91,993 (revised screening total was not recorded)
- Final sampled corpus: 5,000 abstracts
- Reservoir sampling seed: 42
- Metadata enrichment: arXiv API

Dataset:
https://huggingface.co/datasets/common-pile/arxiv_abstracts_filtered

## System configuration

- Embedding model: Qwen/Qwen3-Embedding-0.6B
- Generation model: Qwen/Qwen3.5-9B
- Embedding dimensions: 1024
- Similarity measure: cosine similarity
- Normalized embeddings: Yes
- Maximum embedding sequence length: 8192
- Top-K: 3
- Minimum similarity: 0.70
- Quantization: 4-bit NF4
- Temperature: 0.0
- Maximum generated tokens: 768
- Thinking mode: Disabled
- Generation hardware: NVIDIA Tesla T4

## Evaluation methodology

The evaluation dataset contains 40 questions:

- 10 development questions
- 30 held-out test questions

The development set was used to calibrate retrieval parameters.
The selected parameters were frozen before held-out evaluation.

The held-out test set contains:

- 20 corpus-derived questions
- 3 independently formulated answerable questions
- 7 insufficient-evidence questions

Both experimental conditions use the same generation model.
RAG receives retrieved scientific abstracts, whereas No-RAG
answers without retrieval.

Answer correctness and evidence grounding were assessed using
AI-assisted evaluation with human verification.

AI assistance was also used during question formulation and
implementation, with researcher review and approval.

## Main results

| Metric | Held-out result |
|---|---:|
| Retrieval Hit Rate@3 | 73.91% |
| Retrieval Recall@3 | 71.74% |
| MRR@3 | 0.7391 |
| RAG answer accuracy | 69.57% |
| No-RAG answer accuracy | 56.52% |
| Absolute accuracy improvement | 13.04 percentage points |
| Citation validation | 100% |
| Evidence grounding | 65.00% |
| Abstention accuracy | 80.00% |
| Insufficient-evidence detection | 85.71% |
| Exact McNemar p-value | 0.5488 |

Answer accuracy is calculated over 23 answerable test questions.
Evidence grounding is calculated over 20 substantive RAG responses.
The observed accuracy improvement is not statistically significant.

## Installation

Install the dependencies using:

    pip install -r requirements.txt

The quantized generation experiment requires a suitable
CUDA-compatible environment. The original generation experiments
were conducted in Google Colab using an NVIDIA Tesla T4 GPU.

The dependency list is not an exact historical GPU environment
lockfile. The CPU analysis environment is documented separately.

## Running the system

Run commands from the project root directory.

Inspect available commands:

    python cybersecurity_rag_exam_qwen.py --help

Retrieve scientific abstracts:

    python cybersecurity_rag_exam_qwen.py retrieve --question "How can machine learning detect phishing attacks?" --top-k 3 --min-similarity 0.70

Generate a RAG answer:

    python cybersecurity_rag_exam_qwen.py ask --question "How can machine learning detect phishing attacks?" --generator-model Qwen/Qwen3.5-9B --top-k 3 --min-similarity 0.70

Reproduce the development experiment:

    python cybersecurity_rag_exam_qwen.py evaluate --generator-model Qwen/Qwen3.5-9B --split development --top-k 3 --min-similarity 0.70 --temperature 0.0 --run-name reproduction_v1

Reproduce the held-out experiment:

    python cybersecurity_rag_exam_qwen.py evaluate --generator-model Qwen/Qwen3.5-9B --split test --top-k 3 --min-similarity 0.70 --temperature 0.0 --run-name reproduction_v1

A separate run name is used to preserve the original results.

The existing corpus and document embeddings can be reused.
Rebuilding the document index is unnecessary for these experiments.

## Project files

- cybersecurity_rag_exam_qwen.py: Main implementation
- cybersecurity_rag_experiment.ipynb: Experimental execution and analysis notebook
- [data_preparation_handover.txt](data_preparation_handover.txt): Historical data-preparation record documenting the initial and revised relevance audits and Zipf comparison
- requirements.txt: Software dependencies
- cybersecurity_rag_data/processed/: Corpus and embedding index
- cybersecurity_rag_data/evaluation/: Questions, configurations,
  experimental results, scores and analysis
- cybersecurity_rag_data/evaluation/figures/: Final visualizations

## Limitations

- Relatively small evaluation dataset
- Corpus-derived questions may favor retrieval
- Few independently formulated answerable questions
- Only one insufficient-evidence development question
- Incomplete gold-document relevance judgments
- Similarity filtering can exclude useful evidence
- Valid citation identifiers do not guarantee faithful answers
- Abstract-level evaluation rather than full-paper evaluation
- AI-assisted scoring with human verification
- Insufficient evidence to establish statistical superiority
- Exact historical dependency versions and model revisions were not fully recorded

## Conclusion

Retrieval augmentation improved observed answer accuracy and
provided more traceable scientific evidence. However, retrieval
failures, unsupported claims and the limited evaluation sample
prevent a conclusion of universal superiority over No-RAG.

The system should be used as a research intelligence support tool,
with scientific claims verified before important business decisions.
