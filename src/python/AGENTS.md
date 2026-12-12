# ESPectre Python Agent Rules

## Runtime Boundaries

- Keep `micro_espectre/` MicroPython-friendly. Do not use `asyncio`, CPython-only APIs, or heavy libraries there.
- Host-side code under `espectre_cli/`, repository `tools/`, and `test/python/` may use established CPython-only libraries. Keep heavy libraries such as `numpy` and `pandas` in host-side analysis, training, and validation tools.
- Set MicroPython configuration defaults in `micro_espectre/config.py`. For shared motion hit limits, edit `src/cpp/runtime/runtime_sensing_schema.h` and [regenerate the bindings](../../CONTRIBUTING.md#sdk-validation).
- Use type hints where the target runtime supports them and they improve the contract.
- Use `config_local.py` or the documented local environment for device-local connectivity settings.

## Validation

- For changes to shared detection, calibration, features, preprocessing, or exported weights, run the [relevant regression tests](../../test/cpp/README.md#source-ownership) and follow the [required validation](../../docs/ML_TRAINING.md#required-validation).
- Run the full Python baseline only when the changed surface spans multiple Python owners or when contribution-level validation is requested:

```bash
.venv/bin/pytest test/python -q --tb=short
```

- Follow `test/AGENTS.md` before modifying tests. Follow `tools/AGENTS.md` for host-side research, ML, dataset, benchmark, or report workflows.
