"""Optional browser integration check. Uses controlled OCR, real HTTP and SQLite.

Install Playwright and its Chromium separately; this is not a model accuracy test.
Run from the demo directory: python tests/browser_calendar.py [--browser PATH]
"""

import argparse
import json
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_server  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402


def run(browser_path, artifacts):
    artifacts.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory, sync_playwright() as playwright:

        def extractor(data):
            return {
                "text": "活动名称：浏览器测试讲座\n开始时间：2026年12月7日14:00 至 12月7日17:30\n结束时间：未提供\n活动地点：一楼",
                "seconds": 0.01,
            }

        server = create_server(extractor, 0, data_dir=directory)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        launch = {"headless": True}
        if browser_path:
            launch["executable_path"] = browser_path
        browser = playwright.chromium.launch(**launch)
        context = browser.new_context(
            viewport={"width": 1440, "height": 1050}, timezone_id="Asia/Shanghai"
        )
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        checks = []
        try:
            # Anchor the fixture month instead of depending on today's date.
            page.goto(f"http://127.0.0.1:{port}/#date=2026-12-07")
            page.locator("#calendar-status").filter(has_text="已读取").wait_for()
            assert page.locator(".month-cell").count() == 42
            # The whole date cell, including its empty area, creates an event.
            cell = page.locator('.month-cell:has([data-day="2026-12-08"])')
            box = cell.bounding_box()
            cell.click(position={"x": box["width"] - 8, "y": box["height"] - 8})
            page.locator("#calendar-editor").wait_for(state="visible", timeout=3000)
            assert page.locator("#cal-start").input_value() == "2026-12-08"
            assert page.locator("#cal-end").input_value() == "2026-12-08"
            assert page.locator("#cal-title").input_value() == ""
            page.locator("#editor-close").click()
            assert len(server.calendar.backup()["events"]) == 0
            checks.append(
                "blank date cell opens prefilled editor without saving on cancel"
            )
            # Adjacent-month days and keyboard activation use the same behavior.
            page.locator('[data-day="2027-01-05"]').click()
            page.locator("#calendar-editor").wait_for(state="visible")
            assert page.locator("#cal-start").input_value() == "2027-01-05"
            page.locator("#editor-close").click()
            page.locator("#month-prev").click()
            page.locator("#month-heading").filter(has_text="2026 年 12 月").wait_for()
            page.locator("#calendar-status").filter(has_text="已读取").wait_for()
            page.locator('[data-day="2026-12-01"]').focus()
            page.keyboard.press("ArrowRight")
            assert not page.locator("#calendar-editor").is_visible()
            page.keyboard.press("Enter")
            page.locator("#calendar-editor").wait_for(state="visible")
            assert page.locator("#cal-start").input_value() == "2026-12-02"
            page.locator("#editor-close").click()
            page.locator('[data-day="2026-12-02"]').focus()
            page.keyboard.press("Space")
            page.locator("#calendar-editor").wait_for(state="visible")
            assert page.locator("#cal-end").input_value() == "2026-12-02"
            page.locator("#editor-close").click()
            checks.append(
                "adjacent month and keyboard date activation prefill correct day"
            )
            page.locator('[data-day="2026-12-07"]').click()
            page.locator("#calendar-editor").wait_for(state="visible")
            assert page.locator("#cal-start").input_value() == "2026-12-07"
            page.locator("#cal-title").fill("持久化测试 <img src=x onerror=alert(1)>")
            page.locator("#cal-start").fill("2026-12-07")
            page.locator("#cal-end").fill("2026-12-08")
            page.locator("#cal-notes").fill("重启后仍保留的备注")
            page.locator("#calendar-save").click()
            page.locator("#calendar-editor").wait_for(state="hidden")
            assert len(server.calendar.backup()["events"]) == 1
            checks.append("manual all-day save through real HTTP")
            page.reload()
            page.locator("#calendar-status").filter(has_text="已读取").wait_for()
            page.locator('[data-day="2026-12-07"]').click()
            page.locator("#editor-close").click()
            assert page.locator(".agenda-event").count() == 1
            assert page.locator(".agenda-event img").count() == 0
            page.locator('.month-cell:has([data-day="2026-12-07"]) .event-chip').click()
            page.wait_for_function(
                "() => !document.querySelector('#calendar-delete').hidden"
            )
            assert page.locator("#cal-notes").input_value() == "重启后仍保留的备注"
            assert page.locator("#editor-heading").text_content() == "编辑日程"
            assert len(server.calendar.backup()["events"]) == 1
            checks.append(
                "existing event chip edits original event without creating another"
            )
            checks.append("reload, retained notes and inert user text")
            second = context.new_page()
            second.goto(f"http://127.0.0.1:{port}")
            second.locator("#calendar-status").filter(has_text="已读取").wait_for()
            second.locator('[data-day="2026-12-07"]').click()
            second.locator("#editor-close").click()
            second.locator(".agenda-event").click()
            second.locator("#cal-title").wait_for(state="visible")
            second.wait_for_function(
                "() => document.querySelector('#calendar-save').disabled === false"
            )
            page.locator("#cal-title").fill("已在第一页面修改")
            page.locator("#calendar-save").click()
            page.locator("#calendar-editor").wait_for(state="hidden")
            second.locator("#cal-title").fill("旧页面修改")
            second.locator("#calendar-save").click()
            second.locator("#editor-status").filter(has_text="其他页面").wait_for()
            assert second.locator("#cal-title").input_value() == "旧页面修改"
            second.close()
            checks.append("two-tab stale update rejected, edits retained")
            page.locator("#screenshot-tab").click()
            page.locator('[data-sample="lecture"]').click()
            page.locator("#extract").wait_for(state="visible")
            page.wait_for_function("() => !document.querySelector('#extract').disabled")
            page.locator("#extract").click()
            page.wait_for_function(
                "() => !document.querySelector('#save-calendar').disabled"
            )
            assert page.locator("#start").input_value().startswith("2026-12-07T14:00")
            assert page.locator("#end").input_value().startswith("2026-12-07T17:30")
            page.locator("#save-calendar").click()
            page.locator("#export-status").filter(has_text="已保存").wait_for()
            page.locator("#end").fill("2026-12-07T18:00")
            page.locator("#save-calendar").click()
            page.locator("#export-status").filter(has_text="已保存").wait_for()
            assert len(server.calendar.backup()["events"]) == 2
            assert any(
                row["event"]["end"].startswith("2026-12-07T18:00")
                for row in server.calendar.backup()["events"]
            )
            checks.append("OCR prefill save and update without duplicate")
            page.locator("#calendar-tab").click()
            page.locator("#calendar-status").filter(has_text="已读取").wait_for()
            page.locator(".agenda-event").filter(has_text="浏览器测试讲座").click()
            page.wait_for_function(
                "() => !document.querySelector('#calendar-ics').hidden"
            )
            with page.expect_download() as result:
                page.locator("#calendar-ics").click()
            data = Path(result.value.path()).read_bytes()
            assert b"DTSTART:20261207T060000Z" in data
            assert b"DTEND:20261207T100000Z" in data
            assert b"UID:" in data
            page.locator("#editor-close").click()
            with page.expect_download() as result:
                page.locator("#calendar-backup").click()
            assert (
                len(json.loads(Path(result.value.path()).read_bytes())["events"]) == 2
            )
            checks.append("stored event ICS and complete JSON backup")
            page.screenshot(
                path=str(artifacts / "calendar-desktop.png"), full_page=True
            )
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            mobile_cell = page.locator('.month-cell:has([data-day="2026-12-09"])')
            box = mobile_cell.bounding_box()
            mobile_cell.click(position={"x": box["width"] - 8, "y": box["height"] - 8})
            page.locator("#calendar-editor").wait_for(state="visible")
            assert page.locator("#cal-start").input_value() == "2026-12-09"
            page.locator("#editor-close").click()
            page.locator('[data-day="2026-12-07"]').click()
            page.locator("#editor-close").click()
            page.screenshot(path=str(artifacts / "calendar-mobile.png"), full_page=True)
            checks.append("desktop and mobile date clicks without horizontal overflow")
            server.shutdown()
            server.server_close()
            thread.join()
            server = create_server(extractor, port, data_dir=directory)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            # Same page holds the old token; refresh must recover after restart.
            page.locator("#calendar-refresh").click()
            page.locator("#calendar-status").filter(has_text="已读取").wait_for()
            assert page.locator(".agenda-event").count() == 2
            checks.append("server restart persistence and session-token recovery")
            page.locator(".agenda-event").filter(has_text="浏览器测试讲座").click()
            page.wait_for_function(
                "() => !document.querySelector('#calendar-delete').hidden"
            )
            page.once("dialog", lambda dialog: dialog.accept())
            page.locator("#calendar-delete").click()
            page.locator("#calendar-editor").wait_for(state="hidden")
            page.locator("#calendar-status").filter(has_text="已删除").wait_for()
            assert len(server.calendar.backup()["events"]) == 1
            checks.append("confirmed deletion persists")
            assert not errors, errors
            print(
                json.dumps(
                    {"checks": checks, "page_errors": errors},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        finally:
            browser.close()
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path(tempfile.gettempdir()) / "wepm-calendar-check",
    )
    args = parser.parse_args()
    run(args.browser, args.artifacts)
