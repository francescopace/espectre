# ESPectre Documentation Agent Rules

## Style And Ownership

- Use clear, concise, technical English and a neutral tone except in product-facing entry points. Prefer bullets or tables only when they improve readability.
- Do not hard-wrap prose. Keep each paragraph and list item on one source line unless Markdown syntax requires a line break.
- Use sentence-case titles and rare, purposeful emoji. Established entry points may retain branding.
- Write internal link text as the reader-facing topic, such as `[performance report](performance/README.md)` or `[ESPHome guide](../src/cpp/frontend/esphome/README.md)`, not a bare filename. A filename is acceptable for ADRs and files the reader must open or edit.
- Prefer short sentences and plain words. Keep maintainer notes, experiment data, and migration history out of user guides; link to the owner instead.
- In reader-facing docs, avoid spec jargon such as "owns", "owner", "canonical", "authoritative", and "surface"; say what a file contains or what a step does. Lead with the answer or decision, cover the common case instead of every edge case, and do not restate a point that another section or document already makes.
- Keep one source of truth per topic. Secondary documents should summarize and link to the owner instead of repeating mutable formulas, metrics, commands, or corpus data.
- Keep frontend-specific setup and firmware workflows in the local frontend README files; link to `API.md` and `DISCOVERY.md` for shared contracts.
- Make public compatibility, controller-support, privacy, and security claims only from repository evidence. Use a validation matrix when coverage is incomplete.

## Topic Owners

- Use `CLI.md` and the relevant frontend README for CLI workflows (`src/python/micro_espectre/README.md` for Micro-ESPectre). Verify syntax with `./espectre --help`.
- Use `SETUP.md` for installation, configuration, placement, first detection, and USB versus OTA for signed releases.
- Put browser fixes by symptom in `web/content/guides/troubleshooting.html` and device log, configuration, external traffic, and CLI diagnostics in `TROUBLESHOOTING.md`.
- Keep installation, shared configuration, and integration basics in `SDK.md`. Edit public header comments and `src/cpp/sdk_integration.dox` for the detailed SDK reference.
- Use `ARCHITECTURE.md` for layers and execution, `CSI.md` for traffic sources and capture, `API.md` for messages, operations, traffic markers, and stream formats, and `DISCOVERY.md` for discovery.
- Use `ALGORITHMS.md` for detector behavior, `ML_DATA_COLLECTION.md` for collection, and `ML_TRAINING.md` for training and validation.
- See the [research and validation map](../README.md#datasets-models-and-validation) for feature analysis and literature. Consult the benchmark and dataset quality reports for the collection backlog.
- Document firmware signing, SDK packaging, and publication in `RELEASING.md`.

## Durable Records

- When a user requests a persistent review, create `docs/review/` with the first dated record. Include stable finding IDs, severity, precise locations, and one progress checklist. Track review completion separately from finding resolution.
- Keep `ROADMAP.md` at the outcome, gate, and sequencing level. Put experiment and collection details in their owning documents.
- Use ADRs for durable architectural or project-level decisions, including important rejected directions. Keep one decision per ADR, preserve its rationale, and update `Status`, `Supersedes`, and `Superseded by` consistently. Follow the template and writing rules in the [ADR guide](adr/README.md).
- Treat `FEATURES.md` as the feature analysis: for each seriously evaluated feature, give its meaning, evidence, limits, and verdict. Group by feature family, not by date. Fitting recipes and split policy go in `ML_TRAINING.md`; current results go in the performance report.
- For measured features, retain the definition, physical interpretation, scale invariance, implementation scope, corpus, split, seed, primary and worst-group metrics, redundancy evidence, verdict, and reason. Mark unavailable evidence instead of reconstructing it.
- Treat `LITERATURE.md` as the external research ledger. Record the source URL, release date, hardware and signal assumptions, methods, results, and ESPectre transfer limits; exclude internal ESPectre research.
- Keep the active unreleased changelog focused on the final cumulative release state. Put superseded experiments in `FEATURES.md` or ADRs, and update only the latest active section unless correcting an explicitly requested fact.

## Generated Material

- Regenerate performance and dataset-quality reports through their owning tools instead of editing them manually. Use `--check-current` with `tools/generate_performance_report.py` for the aggregate performance report and `tools/validate_dataset_quality.py` for dataset-quality reports, following the input-scope requirements in [README.md](../tools/README.md).
- Per-chip firmware reports come from measured `tools/benchmark_firmware.py` runs. That tool has no `--check-current` mode; assess the report against its recorded run evidence and scope.
- Follow `docs/web/AGENTS.md` before changing the public website.
