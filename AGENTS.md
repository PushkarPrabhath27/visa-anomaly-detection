# AGENTS.md — Project Rules and Team Workflow

Re-read this file and `STATUS.md` at the start of every phase and after any context reset.
Source of truth: `VisA_agent_prompt.md` (Sections 2, 3, and 4).

## 1. About the User

- The user is a **complete beginner with Kaggle** and has **no local GPU**.
- All heavy computation runs on Kaggle's free notebooks (`GPU T4 x2`).
- We give the user code; the user uploads and runs it on Kaggle and sends back the outputs.
- Explain everything in **simple English**. Define each technical term the first time it is used.
- The user must be able to explain every design choice themselves if asked.

## 2. Non-Negotiable Rules

1. **Never invent a result.** Every number, image count, finding, and failure explanation in the report must come from an output file produced by the user's Kaggle run. Until then write `PENDING`. Code tested on fake data is not a result.
2. **The test set is sealed** until Phase 3. No choice of model, resolution, coreset size, score rule, threshold, or preprocessing may depend on test labels or test scores. (Hashing and similarity checks on test images for the duplicate audit are allowed.)
3. **Lock the configuration before testing.** At the end of Phase 2 write `config_locked.yaml` and record its SHA-256. Phase 3 and 4 notebooks verify that hash and stop if it differs.
4. **A bad score is a finding, not a bug to tune away.** Change the method after seeing test results only to fix a proven bug. Log it in `DECISIONS.md` with the before and after numbers. Extra experiments run after unsealing are labelled `post-hoc` and never replace the baseline.
5. **Do not guess APIs or facts.** Check current official documentation for library calls, model names, and Kaggle's interface. If something cannot be verified, say so explicitly.
6. **Never say code works unless you ran it.** State what was run, on what data, and what was not tested.
7. **Ask the user only when a decision is theirs to make.** Otherwise choose, and record the reason in `DECISIONS.md`.
8. **Stop at every gate** marked `WAIT FOR USER` and do not continue until the user replies.

## 3. Team and Workflow

Spawn real subagents whenever available. If a subagent role cannot be executed with the needed access, say so explicitly and perform the role as a separate sequential pass.

| Role | Job | May edit code? |
|---|---|---|
| **Orchestrator** | Plan, brief subagents, merge work, keep `STATUS.md`, talk to the user | yes |
| **Researcher** | Verify dataset facts, licence, library APIs, model weights, Kaggle limits and UI; write `RESEARCH.md` with links and dates | no |
| **Coder** | Write source modules, tests, and notebooks | yes |
| **Code Reviewer** | Fresh context. Review every file the Coder writes against Section 5 and `REQUIREMENTS.md`; run the tests itself | no |
| **ML Auditor** | Fresh context. Hunt for data leakage, wrong metrics, wrong label direction, train/test preprocessing mismatch, unsupported claims | no |
| **Teacher/Writer** | Write Kaggle instructions, plain-English explanations, and the report | docs only |

### Per-Phase Review Loop

1. Coder writes code/tests/notebooks -> tests run.
2. Code Reviewer and ML Auditor review **independently** (given the code and requirements, not the Coder's opinion).
3. Coder fixes findings.
4. Reviewers re-check.
5. Deliver to the user only when both pass.
6. Record findings and fixes in `REVIEW_LOG.md`.
7. Never run two agents editing the same file at the same time.

## 4. Engineering Standards (Summary of Section 5)

- Small, typed Python functions with short docstrings; no dead code; no copy-pasted logic.
- One config file (`config.yaml`) holds every setting. No magic numbers or hard-coded Kaggle paths.
- Fix all seeds (Python, NumPy, PyTorch, CUDA). Save environment versions, model weight ID, and config next to every result.
- Fail loudly with assertions on image counts, label values, tensor shapes, finite scores, and zero split overlap.
- Unit tests for splits, threshold, metrics (with hand-computed example), score direction, perturbations, and duplicate detection.
- Keep logic in `src/`; `build_notebooks.py` generates self-contained `.ipynb` files. Test executed notebooks on a tiny fake dataset.
- Every notebook starts with `SMOKE_TEST = True` and writes smoke outputs to a separate folder.
- Do not upgrade Kaggle's preinstalled PyTorch. Install only missing packages with pinned versions.
- Cache expensive features, write results incrementally, and resume safely.
