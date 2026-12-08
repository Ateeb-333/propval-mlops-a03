"""Capture the Airflow UI for the reproducible scheduler run."""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

BASE = "http://127.0.0.1:8080/dags"
TRAIN = "retrain_and_promote_pipeline"
SCORE = "batch_scoring_pipeline"


def main():
    output = Path("airflow-evidence")
    output.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        for dag, run, task in ((TRAIN, "evidence_train", "train_random_forest"),
                               (SCORE, "evidence_recovery", "compute_monitoring_stats")):
            page.goto(f"{BASE}/{dag}/runs/{run}")
            expect(page.get_by_role("button", name="Show graph", exact=False)).to_be_visible(timeout=20000)
            page.get_by_role("button", name="Show graph", exact=False).click()
            expect(page.locator(".react-flow__node").first).to_be_visible(timeout=10000)
            page.screenshot(path=output / f"{dag}-graph.png")
        page.goto(f"{BASE}/{TRAIN}/runs/evidence_train/tasks/train_random_forest/xcom")
        expect(page.get_by_text("return_value", exact=True)).to_be_visible(timeout=15000)
        page.screenshot(path=output / "airflow-xcom.png")
        page.goto(f"{BASE}/{SCORE}/runs/evidence_failure/tasks/check_inputs_and_model")
        expect(page.get_by_text("FileNotFoundError", exact=False).first).to_be_visible(timeout=15000)
        page.screenshot(path=output / "airflow-retry.png")
        page.goto(f"{BASE}/{SCORE}/runs/evidence_recovery")
        expect(page.get_by_text("evidence_recovery", exact=True).first).to_be_visible(timeout=15000)
        page.screenshot(path=output / "airflow-recovery.png")
        browser.close()


if __name__ == "__main__":
    main()
