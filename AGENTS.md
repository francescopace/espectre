# ESPectre Agent Rules

## Scope And Routing

- Write code, comments, documentation, filenames, and commit messages in English. Use the Oxford comma in project documentation and user-facing text.
- Treat `src/cpp/` as production firmware, `src/python/micro_espectre/` as the MicroPython device path, `src/python/espectre_cli/` as host CLI code, and `tools/` as host-side tools and packaged applications.
- Update the existing topic owner by default. Create a new Markdown document only when the user requests a persistent record or repository policy requires a new ADR or review record.
- Before reviewing or changing files, read each `AGENTS.md` on the path from the repository root to the directories in scope.

## Context Discipline

- On a dirty worktree, inspect diffs only for paths in scope; never dump the entire diff as an exploratory step.
- Use search to locate relevant sections of large files. Keep command output bounded and avoid rereading settled material.
- Exclude build trees, vendored code, generated pages, datasets, and generated reports from discovery unless the task explicitly targets them.
- During reviews, report findings without editing files and limit Git to read-only commands. Proceed to implementation, hardware diagnosis, release work, or changes to Git or GitHub state (including commits, rebases, and pushes) only on explicit request.
- Prefer concise test output, such as `-q --tb=short` for pytest. Redirect verbose build, test, benchmark, and hardware output to a temporary log. Report the exit status and summary on success; on failure, inspect a bounded diagnostic tail and expand or rerun only where needed.
- Never run an unbounded serial monitor in the foreground. Use a fixed duration, an event filter, or a temporary log, and read only the relevant interval.

## Source Of Truth

- Consult the implementation and its local README when you need to understand behavior or workflows. Use the documentation map in `README.md` only when ownership is unclear.
- Use `./espectre --help` for current CLI syntax and the canonical registry, schema, or generated artifact for machine-consumed contracts.
- Treat large ledgers such as `docs/FEATURES.md` and `docs/LITERATURE.md` as targeted references: search for the relevant entry or heading instead of reading them in full.
- Verify current-state documentation against implementation, runtime schemas, and generated artifacts. Distinguish deployed, partial, and target behavior.

## Production Boundaries

- Gate device features on the hardware and runtime capabilities they require. Support every compatible project target, and identify which targets have been validated on hardware.
- Never enable Wi-Fi promiscuous mode, including in tests and diagnostics. Capturing CSI only while associated is a public privacy commitment, stated in `docs/CSI.md` and on the website security page.
- Preserve **one message model, multiple transports**: MQTT, Direct HTTP, and future transports carry the same canonical JSON contract and application version; transport framing and delivery policy stay outside that model.
- Treat `docs/API.md`, `docs/DISCOVERY.md`, and the canonical protocol registry or schema as the owners of messages, operations, discovery metadata, and version semantics. Do not create transport-specific envelopes, aliases, or constants.
- Require cross-transport parity for serialized messages, validation, and capability schemas; engine-level semantic parity alone is insufficient.
- Enforce the dependency direction `Frontend -> Runtime -> Core`; lower layers must not include, query, or call higher layers.
- Do not modify the CSI data format without updating both `C++` and Python implementations.
- Prototype sensing and detector changes in Python, validate them, and then port production behavior to the shared `C++` layers and relevant frontends. Keep shared detection and calibration algorithms aligned between `C++` and Python.
- Run `.venv/bin/python -m tools.lib.motion_dataset` to install the pinned [motion Parquet dataset](https://huggingface.co/datasets/espectre-dev/motion) before dataset tests, training, or report generation. Keep recordings and the local `data/recordings.json` catalog outside Git. Keep the generated inference fixture `data/auto_generated/ml_test_data.parquet` in Git.
- For presence research, use the [public Parquet dataset](https://huggingface.co/datasets/espectre-dev/presence) through `tools/lib/presence_dataset.py` and the [pinned replay](tools/README.md#clocked-c5-replay). Stage new captures and private notes outside Git. Follow the [collection guide](docs/ML_DATA_COLLECTION.md#presence-experiments) to publish consented signals and anonymized annotations together. Preserve uncertainty and evidence sources. Keep identifiers, private notes, and detector predictions out of public labels.
- Keep maintained research algorithms and runnable replays in `tools/`, scientific results and discarded alternatives in `docs/FEATURES.md`, and cross-review decisions in `docs/review/`. Treat `.tmp/experiments/` as disposable scratch space. Do not rely on local archives for reproducibility.
- Before removing research inputs, verify the published revision and manifest, compare packet hashes and ordered replay groups, and check detector decisions against the previous reference, including motion and unknown states. Record any intentional differences. Preserve active study dependencies and unpublished evidence. Remove verified temporary copies only when cleanup is authorized.
- Do not hardcode WiFi or MQTT credentials. Use local configuration files that remain outside production defaults.

## Workflow And Validation

- For implementation tasks, start with targeted local checks, then run the parity, integration, generated-artifact, or frontend checks the change requires.
- Fix regressions you introduce and rerun affected checks without separate approval. Broaden or repeat passing checks only for new changes, failures, or unresolved concerns.
- If a required check is blocked, finish independent work and report what remains unverified and why.
- Do not build firmware, or flash, erase, provision, or reset physical devices, unless the user asks. Validate through host-side tests otherwise.
- Never skip, disable, or weaken tests to make them pass. Ask before changing a supported behavior expectation unless the user has already authorized that behavior change.
- Update the owning documentation when public behavior, configuration, protocol, or operator workflow changes.
- Do not mutate GitHub state, including commenting, closing, merging, labeling, pushing, or changing releases, unless the user explicitly requests it.

## Common Commands

```bash
./espectre --help                                  # CLI namespaces and workflows
.venv/bin/pytest test/python -q --tb=short         # full Python baseline
./test/cpp/run_all_tests.sh                        # full host-side C++ suite
./test/cpp/run_all_tests.sh -R <test_name>         # one C++ test target
.venv/bin/ruff check src/python tools test/python .github/scripts  # Python quality
```

CI also reports Cppcheck findings for `src/cpp/` and `test/cpp/`, and ESLint findings for the website JavaScript; the `cpp` and `javascript` jobs in `.github/workflows/codeql.yml` hold the exact commands. Run the matching check when you change those files. Subtree rules list the narrower gates, such as SDK surface, parity, and generated-report checks.

## Environment, Contributions, And Dependencies

- Prefer the repository `./espectre` wrapper for local workflows. Use the repository virtual environment for direct Python commands when available; the wrapper uses `.venv` automatically.
- ESP-IDF frontend builds require the ESP-IDF environment that provides `idf.py`.
- Use Conventional Commits with an imperative, concrete, lower-case subject of at most 72 characters. Commits intended for contribution require a valid `Signed-off-by` trailer; prefer `git commit -s`. Do not add AI attribution trailers such as `Co-Authored-By: Claude`. A human co-author trailer is fine when the maintainer asks for it. Include roadmap and changelog updates in the commit that does the work, not in a separate commit.
- Use `develop` as the default PR target; `main` is release-only. Do not bypass branch protection, push directly to `main`, force-push protected branches, or merge with failing required checks.
- Keep pull requests free of merge commits, update their branches by rebasing, and integrate them with Rebase and merge. Do not use merge commits or squash merges.
- Use `--force-with-lease` only on a pull request source branch when a user-authorized rebase or amendment requires rewriting published commits.
- ESPectre is GPLv3 with separately offered commercial licenses. Do not add dependencies incompatible with GPLv3, and preserve the dual-distribution constraints described by the specialized subtree rules.
- Use `requirements.txt` for base Python dependencies, `requirements-ml.txt` for ML and training extras, and the [application requirements](tools/AGENTS.md#host-side-scope) for container images.
