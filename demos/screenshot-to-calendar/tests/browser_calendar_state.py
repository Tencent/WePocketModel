"""Refresh/month persistence regression using real HTTP and SQLite, no model.

python tests/browser_calendar_state.py [--browser PATH]
"""

import argparse
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_server  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402


def ready(page):
    page.locator("#calendar-status").filter(has_text="已读取").wait_for()


def run(browser_path):
    with tempfile.TemporaryDirectory() as directory, sync_playwright() as playwright:
        server = create_server(None, 0, data_dir=directory)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        options = {"headless": True}
        if browser_path:
            options["executable_path"] = browser_path
        browser = playwright.chromium.launch(**options)
        context = browser.new_context(timezone_id="Asia/Shanghai")
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            page.goto(base)
            ready(page)
            # Save into a different month from today, as in the user's report.
            page.locator("#calendar-new").click()
            page.locator("#cal-title").fill("跨月刷新回归测试")
            page.locator("#cal-start").fill("2026-11-11")
            page.locator("#cal-end").fill("2026-11-11")
            page.locator("#calendar-save").click()
            page.locator("#calendar-editor").wait_for(state="hidden")
            page.locator("#calendar-status").filter(has_text="已保存").wait_for()
            # Reach the saved month explicitly even on the old implementation.
            if page.locator("#month-heading").inner_text() != "2026 年 11 月":
                page.locator("#month-prev").click()
                ready(page)
                page.locator('[data-day="2026-11-11"]').click()
                page.locator("#editor-close").click()
            assert page.locator(".agenda-event").count() == 1
            saved = server.calendar.backup()["events"]
            assert len(saved) == 1
            page.reload()
            ready(page)
            assert page.locator("#month-heading").inner_text() == "2026 年 11 月", (
                "refresh reset the month containing the persisted event"
            )
            assert (
                page.locator('[data-day="2026-11-11"]').get_attribute("aria-pressed")
                == "true"
            )
            assert page.locator(".agenda-event").count() == 1
            assert server.calendar.backup()["events"] == saved
            print(
                "PASS: different-month saved event and selected date survive page reload"
            )

            another = context.new_page()
            another.goto(base)
            ready(another)
            assert another.locator("#month-heading").inner_text() == "2026 年 11 月"
            assert another.locator(".agenda-event").count() == 1
            another.close()
            print("PASS: reopening calendar restores last date preference")

            page.goto(base + "/#date=2027-02-17")
            page.locator("#month-heading").filter(has_text="2027 年 2 月").wait_for()
            ready(page)
            assert (
                page.locator('[data-day="2027-02-17"]').get_attribute("aria-pressed")
                == "true"
            )
            page.reload()
            ready(page)
            assert page.locator("#month-heading").inner_text() == "2027 年 2 月"
            page.locator("#month-today").click()
            ready(page)
            today = page.locator('.day-number[aria-current="date"]').get_attribute(
                "data-day"
            )
            page.reload()
            ready(page)
            assert (
                page.locator(f'[data-day="{today}"]').get_attribute("aria-pressed")
                == "true"
            )
            print("PASS: explicit date link and Today preserve the chosen view")

            blocked = browser.new_context(timezone_id="Asia/Shanghai")
            blocked.add_init_script(
                "Storage.prototype.getItem = Storage.prototype.setItem = function(){throw new DOMException('blocked','SecurityError');}"
            )
            restricted = blocked.new_page()
            restricted.on("pageerror", lambda error: errors.append(str(error)))
            restricted.goto(base + "/#date=2026-11-11")
            ready(restricted)
            assert restricted.locator(".agenda-event").count() == 1
            restricted.locator("#month-next").click()
            ready(restricted)
            restricted.reload()
            ready(restricted)
            assert restricted.locator("#month-heading").inner_text() == "2026 年 12 月"
            blocked.close()
            print("PASS: URL restores view even when browser storage is blocked")

            # Restart the actual server against the same disk file, then reload.
            page.goto(base + "/#date=2026-11-11")
            ready(page)
            server.shutdown()
            server.server_close()
            thread.join()
            server = create_server(None, server.server_port, data_dir=directory)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            page.reload()
            ready(page)
            assert page.locator(".agenda-event").count() == 1
            assert server.calendar.backup()["events"] == saved
            assert not errors, errors
            print(
                "PASS: server restart preserves exact database records and visible day"
            )
        finally:
            browser.close()
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    run(parser.parse_args().browser)
