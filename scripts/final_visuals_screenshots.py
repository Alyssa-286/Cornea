"""Capture genuine CorneaScope screenshots for the final documentation (reports/FINAL_VISUALS/screenshots/).

Runs against the THROWAWAY instance (port 8001, separate CS_DATA_DIR, generated local test account from
.claude/launch.json) - never the user's own instance on port 8000. Uploads real dataset originals through the page's
real <input type="file"> element (Playwright set_input_files = the browser's file-chooser path), then clicks Grade.
Usage: python scripts/final_visuals_screenshots.py   (needs the system `playwright` package + Chromium)
"""
import json, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "FINAL_VISUALS" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
cfg = next(c for c in json.loads((ROOT / ".claude" / "launch.json").read_text())["configurations"] if c["name"] == "corneascope-throwaway")
USER, PWD = cfg["env"]["CS_OPERATOR_USER"], cfg["env"]["CS_OPERATOR_PASSWORD"]
BASE = "http://127.0.0.1:8001"
D = ROOT / "datasets" / "Nucleus"
UPLOADS = {
    "control": D / "Control/40x/Nuc_c_40x_1.jpg",
    "mild": D / "MET/5 mM met 7 days/63x/Nuc_MET7_63X_11.jpg",
    "insufficient": D / "Hypo+Met/Hypo +2.5mM MT 7 D 2/63x/Nuc_H7_MET7_63X_1.png",
}
log = {}

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
    pg.goto(BASE)
    pg.fill("input:not([type=password])", USER)
    pg.fill("input[type=password]", PWD)
    pg.click("button:has-text('Sign in')")
    pg.wait_for_selector("text=Command Centre")
    pg.goto(BASE + "/nucleus"); pg.wait_for_timeout(2500)
    pg.screenshot(path=str(OUT / "01_nucleus_page_overview.png"), full_page=False)
    pg.click("text=8 · Severity (provisional)"); pg.wait_for_timeout(800)
    pg.screenshot(path=str(OUT / "02_severity_tab_before_upload.png"))

    def grade(files, shot, full=True):
        pg.set_input_files("input[type=file]", [str(f) for f in files])
        pg.wait_for_timeout(300)
        pg.screenshot(path=str(OUT / f"{shot}_selected.png"))
        with pg.expect_response(lambda r: "/api/nucleus/severity/provisional" in r.url, timeout=180000) as resp:
            pg.click("button:has-text('Grade')")
        r = resp.value
        body = r.json()
        log[shot] = {"status": r.status, "files": [f.name for f in files],
                     "predictions": [{k: v for k, v in x.items() if k != "overlay"} for x in body.get("predictions", [])]}
        pg.wait_for_selector("text=Provisional grades"); pg.wait_for_timeout(600)
        card = pg.locator(".pred-card").first
        card.scroll_into_view_if_needed()
        card.screenshot(path=str(OUT / f"{shot}_result_card.png"))
        pg.screenshot(path=str(OUT / f"{shot}_result_page.png"), full_page=full)

    grade([UPLOADS["control"]], "03_control")
    grade([UPLOADS["mild"]], "04_mild")
    grade([UPLOADS["insufficient"]], "05_insufficient")
    grade(list(UPLOADS.values()), "06_batch_three_images")
    # condition pilot tab, to show it stays separate
    pg.click("text=7 · Condition pilot"); pg.wait_for_timeout(1500)
    pg.screenshot(path=str(OUT / "07_condition_pilot_tab_separate.png"))
    # validated-severity endpoint stays 409
    r409 = pg.request.post(BASE + "/api/nucleus/severity/predict", headers={"X-CS-Request": "1"}, multipart={"files": {"name": "x.jpg", "mimeType": "image/jpeg", "buffer": UPLOADS["control"].read_bytes()}})
    log["validated_severity_predict"] = {"status": r409.status, "body": r409.text()[:300]}
    b.close()
(OUT / "screenshot_api_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
print(json.dumps({k: (v.get("status"), [x.get("prediction") for x in v.get("predictions", [])]) for k, v in log.items()}, indent=1))
