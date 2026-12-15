#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Render SDK device measurements from passing C++ firmware benchmarks."""

import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean
from string import Template


DOCS = Path(__file__).resolve().parents[2] / "docs"
TEMPLATE = DOCS / "web/content/sdk/detectors.template.html"
REPORTS = sorted((DOCS / "performance").glob("ESP32*.md"))


def render_detectors() -> str:
    samples = {"Lightweight": [], "High Accuracy": []}
    for path in REPORTS:
        for section in re.split(r"^### ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
            title, _, body = section.partition("\n")
            frontend, _, profile = title.partition(" ")
            if frontend not in {"Native", "ESPHome", "Matter"} or profile not in samples:
                continue
            if "Result: **PASS**" not in body:
                continue
            detection = re.search(r"\| Detection average \| ([0-9.]+) us \|", body)
            cpu = re.search(r"\| Runtime load \| ([0-9.]+)% mean \|", body)
            if not detection or not cpu:
                raise ValueError(f"Missing measurements for {title} in {path}")
            samples[profile].append((Decimal(detection[1]), Decimal(cpu[1])))

    values = {}
    for profile, runs in samples.items():
        if not runs:
            raise ValueError(f"No passing C++ benchmarks for {profile}")
        key = profile.lower().replace(" ", "_")
        values[f"{key}_runs"] = str(len(runs))
        detection_ms = mean(us for us, _ in runs) / 1000
        runtime_cpu = mean(cpu for _, cpu in runs)
        values[f"{key}_ms"] = str(detection_ms.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
        values[f"{key}_cpu"] = str(runtime_cpu.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(values)


if __name__ == "__main__":
    sys.stdout.write(render_detectors())
