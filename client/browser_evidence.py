"""Capture browser-test evidence for the application under test."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto("http://127.0.0.1:8000/docs")
        expect(page.get_by_role("heading", name="PropVal Analytics", exact=False)).to_be_visible(timeout=15000)
        page.screenshot(path=args.output / "swagger.png", full_page=True)
        page.goto("http://127.0.0.1:8501")
        predict = page.get_by_role("button", name="Predict", exact=True)
        expect(predict).to_be_visible(timeout=15000)
        predict.click()
        expect(page.get_by_text("Estimated median value", exact=False)).to_be_visible()
        page.screenshot(path=args.output / "frontend-valid.png", full_page=True)
        income = page.get_by_role("spinbutton", name="MedInc", exact=True)
        income.fill("0")
        income.press("Tab")
        predict.click()
        expect(page.get_by_text("HTTP 422", exact=False)).to_be_visible()
        page.screenshot(path=args.output / "frontend-invalid.png", full_page=True)
        page.get_by_role("button", name="Refresh stats").click()
        expect(page.get_by_text("2,064 records", exact=False)).to_be_visible()
        page.screenshot(path=args.output / "frontend-stats.png", full_page=True)
        page.get_by_role("button", name="Reload Champion Model").click()
        expect(page.get_by_text("Reloaded v2.0.0", exact=False)).to_be_visible()
        page.screenshot(path=args.output / "frontend-reload.png", full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
