---
name: feature-workflow
description: >-
  Lean 5-stage feature development workflow (Plan -> Build -> Tests -> Docs -> Commit)
  for building features cleanly without SpecKit bloat or excessive files. Use
  whenever starting, implementing, or finishing any milestone, feature, or
  subtask from TASKS.md in this repository.
---

# Lean Feature Workflow (Plan -> Build -> Tests -> Docs -> Commit)

A strict, low-overhead workflow for every task in `TASKS.md`. Keeps discipline high and file count minimal.

## Core Principles

1. **Anti-Bloat / Single-File Rule**:
   - **Small tasks** (config, minor refactor, single doc): Plan in 5–10 bullet points directly in chat — do **not** create a feature file.
   - **Full features** (new module/component): Create **at most 1 concise file** at `docs/features/<id>-<slug>.md` (target: 40–80 lines, bullets & tables only). Never create separate `spec.md`, `plan.md`, `tasks.md`, `checklist.md`, or `contracts.md` files per feature.
2. **KISS & Scope Discipline**:
   - Follow `docs/SRS.md` and `TASKS.md` order.
   - Do not add security/encryption boilerplate (explicitly out of scope).
   - Do not pull Phase 2 features into Phase 1 code — only preserve clean interfaces so Phase 2 can plug in later.
3. **Shared Interfaces First**:
   - Keep `VideoSource` (simulator / recorded video / live RTSP / overhead cam), `Perception + Control`, `Overlay/Recorder`, and `CarActuator` decoupled via explicit data contracts (`Frame`, `LaneState`, `ControlCommand(wheel, speed)`).
4. **English-Only Repo Standard**:
   - All documentation, code, comments, commit messages, logs, and UI strings MUST be written in English.

---

## Stage 1: Plan

Before writing code:
1. Read the relevant section in `TASKS.md` and `docs/SRS.md` (once it exists).
2. Draft a concise plan (in chat for small tasks, or using the template below in `docs/features/<id>-<slug>.md` for full features):
   - **Goal**: 1–2 sentences.
   - **Interfaces / Contracts**: Exact inputs, outputs, and units (e.g., `wheel: 0..100`, `speed: 0..100`, CSV columns).
   - **Files**: Exact files to create or modify.
   - **Subtasks**: 3–6 concrete steps.
   - **Acceptance & Edge Cases**: Test cases that define "done" (including bad/black/blurry frames or latency constraints when relevant).
3. **Check-in gate**: If the task involves algorithmic choices, architecture trade-offs, or user preferences, present the short plan and get user confirmation before coding. Otherwise, proceed to Stage 2.

---

## Stage 2: Build

1. Implement strictly what is in the plan — no scope creep.
2. Keep modules small, readable, and easy for non-CS students to run (KISS).
3. Include safety defaults where hardware/control is involved (clamping values, fail-safe stop on disconnect/error, bad-frame rejection).

---

## Stage 3: Tests

No code feature is complete until verified:
1. Write focused automated tests in `tests/` covering:
   - Happy path (core behavior and contract compliance).
   - Edge cases (e.g., black/corrupted frames, boundary steering/speed, empty/missing input, track boundaries).
   - Integration smoke test where applicable (e.g., 1 simulation loop or passive video pipeline producing valid overlay + CSV).
2. Run the test suite (e.g. `pytest`) and confirm all tests pass with zero skipped failures.
3. If visual output is produced (simulator frame / overlay video), perform a quick sanity check on sample output.

---

## Stage 4: Docs

Keep documentation short, factual, and synced with reality:
1. Mark completed items `[x]` in `TASKS.md`.
2. If a feature file `docs/features/<id>-<slug>.md` exists, fill in its short **Result & Verification** section (3–5 bullets: what was built, exact test command & result, known limitations).
3. Update `README.md` **only** if setup steps, CLI commands, or top-level architecture changed.

---

## Stage 5: Commit

Once tests pass and docs are updated, commit all changes belonging to the finished feature:
1. Inspect `git status` and `git diff --stat` to verify that only files belonging to this feature are included (no stray temp files, recordings, or unrelated edits).
2. Stage all changes for the feature (source code, tests, docs, `TASKS.md`, and feature notes).
3. Create a single clean commit with a concise English commit message referencing the task ID (e.g., `feat(1.2): implement track configs and RC car physics`).
4. Verify `git status` shows the feature's changes are committed. Do **not** push to remote unless explicitly requested by the user.

---

## Compact Feature Template (`docs/features/<id>-<slug>.md`)

```markdown
# <ID>: <Feature Name>

## 1. Plan
- **Goal**: <1-2 sentences>
- **Contracts**: <Input -> Output types/ranges>
- **Files**: `<path1>`, `<path2>`
- **Subtasks**:
  - [ ] <subtask 1>
  - [ ] <subtask 2>
- **Done Criteria & Edge Cases**:
  - <criterion 1>
  - <edge case 1>

## 2. Result & Verification
- **Built**: <2-3 bullets summarizing final implementation>
- **Tests**: `<command>` -> `<pass summary>`
- **Notes / Limits**: <optional 1-2 bullets>
```
