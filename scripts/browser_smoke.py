"""Smoke-test Gradio through Chromium against fresh, disposable loopback services."""
import argparse
import os
from contextlib import ExitStack
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]


def port_pair():
    with socket.socket() as a, socket.socket() as b:
        for sock in (a, b):
            sock.bind(("127.0.0.1", 0))
        return a.getsockname()[1], b.getsockname()[1]


def start(stack, script, env, folder, ready):
    with (folder / (script + ".log")).open("w") as log:
        process = subprocess.Popen([sys.executable, "-u", script], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)

    def stop():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    stack.callback(stop)
    direct = build_opener(ProxyHandler({}))
    deadline = monotonic() + 40
    while monotonic() < deadline and process.poll() is None:
        try:
            with direct.open(ready, timeout=1) as reply:
                if reply.status == 200:
                    return
        except (URLError, TimeoutError):
            sleep(.2)
    log = (folder / (script + ".log")).read_text(errors="replace")
    raise RuntimeError(f"{script} was not ready at {ready}\n{log[-2500:]}")


def check(page, url, width, submit, expect):
    page.goto(url, wait_until="domcontentloaded")
    expect(page.get_by_text("OBSERVE ONLY", exact=True)).to_be_visible(timeout=16000)
    expect(page.get_by_text("Synthetic sessions", exact=False).filter(visible=True).first).to_be_visible()
    if submit:
        expect(page.get_by_text("No events yet.", exact=False).filter(visible=True).first).to_be_visible()
        page.get_by_role("tab", name="Test event").click()
        page.get_by_role("button", name="Score event").click()
        expect(page.get_by_text("model_tier", exact=False).filter(visible=True).first).to_be_visible(timeout=15000)
        page.get_by_role("tab", name="Review queue").click()
    refresh = page.get_by_role("button", name="Refresh queue")
    expect(refresh).to_be_visible()
    if not submit:
        refresh.click()
    row = page.get_by_text(re.compile(r"^DEMO-[a-f0-9]+$")).filter(visible=True).first
    expect(row).to_be_visible(timeout=15000)
    row.click()
    expect(page.get_by_text("Graph context (advisory)", exact=False).filter(visible=True).first).to_be_visible()
    sizes = page.evaluate("({content:document.documentElement.scrollWidth, viewport:document.documentElement.clientWidth})")
    if sizes["viewport"] != width or sizes["content"] > width + 4:
        raise AssertionError(f"{width}px review queue does not fit: {sizes}")
    print(f"{width}px: loopback demo event, review queue, row selection and advisory evidence visible")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", help="optional path to a local Chromium executable")
    parser.add_argument("--model-dir", type=Path,
                        help="optional trusted synthetic artifacts/model directory; otherwise train in a temp directory")
    args = parser.parse_args()
    try:
        from playwright.sync_api import expect, sync_playwright
    except ImportError as exc:
        raise SystemExit("Install the optional browser tools: pip install playwright && python -m playwright install chromium") from exc

    with tempfile.TemporaryDirectory(prefix="fraudshield-browser-") as temp, ExitStack() as stack:
        folder = Path(temp)
        api, ui = port_pair()
        api_url, ui_url = f"http://127.0.0.1:{api}", f"http://127.0.0.1:{ui}"
        shutil.copy(ROOT / "rules" / "rules.yaml", folder / "rules.yaml")
        env = {**os.environ, "ARTIFACTS_DIR": temp, "PROPOSALS_PATH": str(folder / "proposals.json"),
               "CASE_STORE_DIR": str(folder / "cases"), "RULES_PATH": str(folder / "rules.yaml"),
               "HOST": "127.0.0.1", "DASHBOARD_HOST": "127.0.0.1", "PORT": str(api), "DASHBOARD_PORT": str(ui),
               "API_BASE_URL": api_url, "SIMULATOR_ENABLED": "false", "REDIS_PORT": "0",
               "OLLAMA_BASE_URL": "http://127.0.0.1:11434", "LLM_BACKEND": "deterministic",
               "EMBEDDING_BACKEND": "tfidf", "GRADIO_ANALYTICS_ENABLED": "False",
               "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
        if args.model_dir:
            shutil.copytree(args.model_dir, folder / "model")
        else:
            subprocess.run([sys.executable, "-m", "models.train", "--out", temp], cwd=ROOT, env=env, check=True,
                           stdout=subprocess.DEVNULL)
        start(stack, "main.py", env, folder, api_url + "/health")
        start(stack, "dashboard.py", env, folder, ui_url)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=args.chromium or None, args=["--disable-dev-shm-usage"])
            for width in (1280, 390, 320):
                context = browser.new_context(viewport={"width": width, "height": 844},
                                              is_mobile=width < 600, has_touch=width < 600)
                check(context.new_page(), ui_url, width, width == 1280, expect)
                context.close()
            browser.close()


if __name__ == "__main__":
    main()
