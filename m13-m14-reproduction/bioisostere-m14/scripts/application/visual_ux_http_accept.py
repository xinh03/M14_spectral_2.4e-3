#!/usr/bin/env python3
"""HTTP-level acceptance for visual enhancement resources.

Verifies the running service serves the new visual-enhance assets and that
the rendered HTML references them. Browser E2E is the stronger dynamic check;
this HTTP layer proves the resource pipeline is wired end-to-end.
"""
from __future__ import annotations

import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8765"


def fetch(path: str) -> tuple[int, bytes]:
    url = BASE + path
    with urllib.request.urlopen(url, timeout=15) as resp:
        return resp.status, resp.read()


def main() -> None:
    checks = []

    # 1. HTML references both new assets
    status, html = fetch("/")
    assert status == 200, f"home page status {status}"
    html_text = html.decode("utf-8")
    checks.append(("html references visual-enhance.css", "visual-enhance.css" in html_text))
    checks.append(("html references visual-enhance.js", "visual-enhance.js" in html_text))

    # 2. CSS asset is served and non-empty
    status, css = fetch("/static/visual-enhance.css")
    checks.append(("visual-enhance.css served 200", status == 200))
    checks.append(("visual-enhance.css non-empty", len(css) > 1000))
    css_text = css.decode("utf-8")
    checks.append(("css has particle background", "ve-particles" in css_text))
    checks.append(("css has command palette", "ve-cmdk" in css_text))
    checks.append(("css has dark mode", "prefers-color-scheme: dark" in css_text))
    checks.append(("css has reduced motion", "prefers-reduced-motion" in css_text))
    checks.append(("css has mobile nav", "ve-nav-toggle" in css_text))

    # 3. JS asset is served and non-empty
    status, js = fetch("/static/visual-enhance.js")
    checks.append(("visual-enhance.js served 200", status == 200))
    checks.append(("visual-enhance.js non-empty", len(js) > 2000))
    js_text = js.decode("utf-8")
    checks.append(("js has particle init", "initParticleBackground" in js_text))
    checks.append(("js has count up", "animateCount" in js_text))
    checks.append(("js has command palette", "initCommandPalette" in js_text))
    checks.append(("js has histogram upgrade", "initHistogramUpgrade" in js_text))
    checks.append(("js has mobile nav", "initMobileNav" in js_text))
    checks.append(("js has favicon", "initDynamicFavicon" in js_text))
    checks.append(("js has back to top", "initBackToTop" in js_text))
    checks.append(("js has error boundary", "initErrorBoundary" in js_text))
    checks.append(("js has card tilt", "initCardTilt" in js_text))

    # 4. Original assets still intact
    status, orig_js = fetch("/static/app.js")
    checks.append(("original app.js still served", status == 200 and len(orig_js) > 10000))
    status, orig_css = fetch("/static/styles.css")
    checks.append(("original styles.css still served", status == 200 and len(orig_css) > 1000))

    failed = [name for name, ok in checks if not ok]
    result = {
        "base_url": BASE,
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed),
        "failed": failed,
        "all_passed": len(failed) == 0,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
