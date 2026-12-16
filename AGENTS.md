
# LLM Fine-Tuning Research Project

## Research Context

Read `research.tex` before making substantial changes to this
repository.

This document contains the research objectives, dataset definitions,
evaluation methodology, previous experimental findings, and
development guidelines.

Always use `book.pdf` to help me understand learn LLM Models. If there is a problem that I can facing 
and there is some section in this book that will help solve that problem, then make sure to provide me the sections of the book to read. 

Use `project-context.md` for information on what the previous Codex said to me.


## Primary Objective

Improve Qwen3-4B biomedical question-answering performance through
parameter-efficient fine-tuning on PubMedQA.

## Current Problem

The fine-tuned model currently performs substantially worse than
the pretrained baseline.

Reported BERTScore F1:
- Base model: 0.6436
- Fine-tuned model: 0.3996

## Instructions

- Inspect existing Python files before proposing modifications.
- Trace the complete training-to-evaluation pipeline.
- Identify implementation errors before tuning hyperparameters.
- Verify assumptions against the source code.
- Consult official framework documentation.
- Preserve existing experiment results and checkpoints.
- Never fabricate experimental results.
- Distinguish confirmed bugs from hypothetical causes.
- Run small-scale validation tests before expensive GPU training.
- Document every significant experimental change.
- Prioritize scientific correctness and reproducibility.

## Evaluation

Do not treat BERTScore as the sole measurement of model quality.

Evaluate semantic similarity, factual correctness, contextual
grounding, output formatting, and computational efficiency.

Refer to research.tex for the complete evaluation methodology.

