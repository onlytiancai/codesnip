#!/usr/bin/env python3
"""纸笔听写模式冒烟测试。"""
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
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_timeout(400)

    # 打开纸笔模式，设置停顿 1s，重复 1 次
    page.locator(".paper-toggle").click()
    assert page.locator("#optPaperMode").is_checked(), "纸笔模式开关未生效"
    page.locator("#optWordGap").fill("1")
    page.locator("#optWordGap").dispatch_event("input")
    page.locator("#optRepeat").fill("1")
    page.locator("#optRepeat").dispatch_event("input")
    # 只选第一个单元以加快测试
    page.locator("#btnUnitNone").click()
    page.locator("#unitGrid .unit-item").first.click()
    print("startCount:", page.locator("#startCount").inner_text())
    page.screenshot(path=str(SHOT / "desktop_paper_setup.png"), full_page=False)

    page.locator("#btnStart").click()
    page.wait_for_timeout(300)
    print("paperControls visible:", page.locator("#paperControls").is_visible(),
          "typingArea hidden:", not page.locator("#typingArea").is_visible())
    print("prompt:", page.locator("#quizPrompt").inner_text(), "subhint:", page.locator("#quizSubhint").inner_text())
    print("countdown:", page.locator("#paperCountdown").inner_text())
    page.screenshot(path=str(SHOT / "desktop_paper_quiz.png"), full_page=False)

    # 显示答案（切词后应保持显示并更新为当前词）
    page.locator("#btnPaperReveal").click()
    reveal1 = page.locator("#paperReveal").inner_text().replace("\n", " | ")
    assert page.locator("#paperReveal").is_visible(), "显示答案未生效"
    print("reveal:", reveal1)

    # 暂停 / 继续
    page.locator("#btnPaperPause").click()
    print("paused:", page.locator("#btnPaperPause").inner_text(), page.locator("#paperCountdown").inner_text())
    page.locator("#btnPaperPause").click()
    print("resumed:", page.locator("#btnPaperPause").inner_text())

    # 下一词 / 上一词
    page.locator("#btnPaperNext").click()
    page.wait_for_timeout(150)
    print("next:", page.locator("#quizIdx").inner_text())
    assert page.locator("#paperReveal").is_visible(), "切词后答案被意外隐藏"
    reveal2 = page.locator("#paperReveal").inner_text().replace("\n", " | ")
    assert reveal2 != reveal1, "切词后答案未更新为当前词"
    print("reveal persisted:", reveal2)
    page.locator("#btnPaperPrev").click()
    page.wait_for_timeout(150)
    print("prev:", page.locator("#quizIdx").inner_text())
    assert page.locator("#paperReveal").is_visible(), "上一词后答案被意外隐藏"
    page.locator("#btnPaperReveal").click()
    assert not page.locator("#paperReveal").is_visible(), "手动隐藏答案未生效"

    # 结束并核对
    page.locator("#btnPaperFinish").click()
    page.wait_for_timeout(200)
    print("result title:", page.locator("#resultTitle").inner_text(), "rows:", page.locator(".pr-row").count())
    first = page.locator(".pr-row").first
    en = first.locator(".pr-w").inner_text()
    first.locator('[data-prmark="1"]').click()
    second = page.locator(".pr-row").nth(1)
    second.locator('[data-prmark="0"]').click()
    print("marked:", page.locator("#resCorrect").inner_text(), page.locator("#resRate").inner_text(), page.locator("#prStat").inner_text())
    print("wrongCount badge:", page.locator("#wrongCount").inner_text())
    page.screenshot(path=str(SHOT / "desktop_paper_result.png"), full_page=False)

    # 手动模式（wordGap=0）
    page.locator('.tab[data-view="setup"]').click()
    page.locator("#optWordGap").fill("0")
    page.locator("#optWordGap").dispatch_event("input")
    print("wordGap label:", page.locator("#wordGapVal").inner_text())
    page.locator("#btnStart").click()
    page.wait_for_timeout(1500)
    print("manual countdown:", page.locator("#paperCountdown").inner_text(), "idx:", page.locator("#quizIdx").inner_text())
    page.locator("#btnQuit").click()

    # 手机端纸笔界面
    m = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    m.goto(URL)
    m.evaluate("localStorage.setItem('dict_settings', JSON.stringify({paperMode:true,wordGap:3,repeat:1}))")
    m.reload()
    m.wait_for_timeout(300)
    m.locator("#btnStart").click()
    m.wait_for_timeout(300)
    m.screenshot(path=str(SHOT / "mobile_paper_quiz.png"), full_page=False)
    print("errors:", errors[:10], "count:", len(errors))
    browser.close()
