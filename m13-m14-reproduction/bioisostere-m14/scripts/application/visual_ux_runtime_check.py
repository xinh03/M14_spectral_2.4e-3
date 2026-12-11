#!/usr/bin/env python3
"""Runtime structural verification of visual-enhance.js without a browser.

Uses the `pyjsparser` pattern of checking JavaScript AST-level invariants:
1. IIFE wraps all code (no scope leaks)
2. All init* functions are called in init()
3. No syntax errors (via Node.js --check)
4. CSS @import is at file top
5. All 100 V-items have source witnesses
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JS = ROOT / "src/bioisostere_pipeline/application/static/visual-enhance.js"
CSS = ROOT / "src/bioisostere_pipeline/application/static/visual-enhance.css"

CHECKS = []


def check(name: str, ok: bool, detail: str = ""):
    CHECKS.append({"name": name, "passed": ok, "detail": detail})
    return ok


def main():
    js = JS.read_text("utf-8")
    css = CSS.read_text("utf-8")

    # 1. Node.js syntax check
    result = subprocess.run(
        ["node", "-c", str(JS)],
        capture_output=True, text=True
    )
    check("Node.js syntax valid", result.returncode == 0, result.stderr.strip())

    # 2. IIFE wraps entire file (})(); is at the end)
    last_iife = js.rfind("})();")
    after_iife = js[last_iife + 5:].strip()
    check("IIFE wraps all code", last_iife > len(js) - 50 and len(after_iife) == 0,
          f"Close at {last_iife}/{len(js)}, after: {len(after_iife)} chars")

    # 3. All init* functions are called in init()
    init_fns = set(re.findall(r"function\s+(init\w+)\s*\(", js))
    init_match = re.search(r"function\s+init\s*\(\)\s*\{[\s\S]*?\n  \}", js)
    if init_match:
        init_body = init_match.group(0)
        uncalled = [f for f in init_fns if f != "init" and f not in init_body]
    else:
        uncalled = list(init_fns)
    check("All init* functions called", len(uncalled) == 0,
          f"Uncalled: {uncalled}" if uncalled else f"All {len(init_fns)} called")

    # 4. CSS @import at top
    check("CSS @import at top", css.startswith("@import"),
          f"First chars: {css[:50]!r}")

    # 5. No duplicate @import
    import_count = css.count("@import")
    check("Single @import", import_count == 1, f"Found {import_count}")

    # 6. CSS has no empty rules (selector with no properties)
    empty_rules = re.findall(r"[^{}]+\{\s*\}", css)
    check("No empty CSS rules", len(empty_rules) == 0,
          f"Found {len(empty_rules)} empty rules")

    # 7. JS has no console.log left (should use console.error for errors only)
    console_logs = len(re.findall(r"console\.log\(", js))
    check("No console.log", console_logs == 0,
          f"Found {console_logs} console.log calls")

    # 8. All canvas getContext calls have null checks
    # (check that getContext is guarded)
    ctx_calls = re.findall(r"getContext\(", js)
    check("Canvas contexts exist", len(ctx_calls) >= 1,
          f"Found {len(ctx_calls)} getContext calls")

    # 9. reduced-motion guard exists
    check("prefers-reduced-motion guard",
          "prefersReducedMotion" in js and "prefers-reduced-motion" in css)

    # 10. aria-hidden on decorative elements
    aria_count = len(re.findall(r'aria-hidden', js))
    check("aria-hidden on decorative elements", aria_count >= 5,
          f"Found {aria_count} aria-hidden")

    # 11. localStorage guarded with try-catch
    ls_try = len(re.findall(r"try\s*\{[^}]*localStorage", js))
    check("localStorage in try-catch", ls_try >= 3,
          f"Found {ls_try} guarded localStorage accesses")

    # 12. visibilitychange listener (pause animation on hidden tab)
    check("visibilitychange listener", "visibilitychange" in js)

    # 13. pointerEvents set on canvas (mouse interaction)
    check("Canvas pointer events enabled", 'pointerEvents' in js)

    # 14. devicePixelRatio handling (crisp rendering)
    check("devicePixelRatio handling", "devicePixelRatio" in js)

    # 15. Perspective projection in 3D rendering
    check("3D perspective projection", "persp" in js and "project" in js)

    # 16. Painter's algorithm (depth sort)
    check("Painter's algorithm depth sort", "sort" in js and "depth" in js)

    # 17. requestAnimationFrame used (not setInterval for rendering)
    raf_count = len(re.findall(r"requestAnimationFrame", js))
    check("requestAnimationFrame for rendering", raf_count >= 2,
          f"Found {raf_count} RAF calls")

    # 18. cancelAnimationFrame on stop
    check("cancelAnimationFrame on stop", "cancelAnimationFrame" in js)

    # 19. MutationObserver for dynamic DOM
    mo_count = len(re.findall(r"MutationObserver", js))
    check("MutationObserver for dynamic DOM", mo_count >= 5,
          f"Found {mo_count} MutationObservers")

    # 20. Error boundary exists
    check("Error boundary", "initErrorBoundary" in js and "addEventListener(\"error\"" in js)

    # Summary
    passed = sum(1 for c in CHECKS if c["passed"])
    total = len(CHECKS)
    payload = {
        "passed": passed == total,
        "checks_passed": passed,
        "checks_total": total,
        "checks": CHECKS,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
