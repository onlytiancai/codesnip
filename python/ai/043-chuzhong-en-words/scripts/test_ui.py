#!/usr/bin/env python3
"""静态网页功能冒烟测试（file:// 离线打开方式）。"""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
URL = (ROOT / "site" / "index.html").as_uri()
SHOT = ROOT / "data" / "shots"
SHOT.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, channel="chrome")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append("console: " + m.text) if m.type == "error" else None)
    page.goto(URL)
    page.wait_for_timeout(600)
    print("title:", page.title())
    print("heroStats:", page.locator("#heroStats").inner_text().replace("\n", " "))
    print("versions:", page.locator("#versionPills .pill").count())
    print("books:", page.locator("#bookPills .pill").count())
    print("units:", page.locator("#unitGrid .unit-item").count())
    print("startCount:", page.locator("#startCount").inner_text())
    page.screenshot(path=str(SHOT / "desktop_setup.png"), full_page=True)

    # 开始听写
    page.locator("#btnStart").click()
    page.wait_for_timeout(300)
    print("quiz:", page.locator("#quizIdx").inner_text(), page.locator("#quizModeChip").inner_text())
    # 取正确答案（从结果反馈或词库）
    first_en = page.evaluate("window.VOCAB_DATA[0].units[0].words[0].en")
    # 实际第一题可能乱序/跳过，先在页面反馈中读取正确答案
    page.locator("#answerInput").fill("zzzz_wrong_answer")
    page.locator("#btnSubmit").click()
    page.wait_for_timeout(200)
    print("feedback:", page.locator("#fbBadge").inner_text(), page.locator("#fbAnswer").inner_text())
    page.screenshot(path=str(SHOT / "desktop_quiz.png"), full_page=True)

    # 下一题
    page.locator("#btnNext").click()
    page.wait_for_timeout(200)
    print("next:", page.locator("#quizIdx").inner_text())
    page.locator("#btnQuit").click()

    # 各视图
    for v in ["library", "wrong", "print", "more"]:
        page.locator(f'.tab[data-view="{v}"]').click()
        page.wait_for_timeout(200)
        print("view", v, "active:", page.locator(f"#view-{v}").is_visible())
    page.locator('.tab[data-view="print"]').click()
    page.wait_for_timeout(200)
    print("print sheets:", page.locator(".sheet").count())
    page.screenshot(path=str(SHOT / "desktop_print.png"), full_page=False)

    # 手机视图
    m = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    m.goto(URL)
    m.wait_for_timeout(400)
    m.screenshot(path=str(SHOT / "mobile_setup.png"), full_page=False)
    m.locator("#btnStart").click()
    m.wait_for_timeout(300)
    m.screenshot(path=str(SHOT / "mobile_quiz.png"), full_page=False)
    print("errors:", errors[:10], "count:", len(errors))
    browser.close()
