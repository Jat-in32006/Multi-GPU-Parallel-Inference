"""The animations really run (and really switch off). Drives the BUILT dashboard in headless Firefox and samples computed styles over time:
scroll-reveal, KPI count-up, lazy chart mounting, hero focus-in, timeline bars; then repeats with prefers-reduced-motion and checks that
everything is simply visible at once. Also checks there is no horizontal overflow on a phone width. Skipped if Firefox/geckodriver/selenium or
frontend/dist are missing (build with `cd frontend && npm run build`)."""
import functools
import http.server
import pathlib
import shutil
import socketserver
import threading
import time

import pytest

selenium = pytest.importorskip("selenium")
from selenium import webdriver  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.firefox.options import Options  # noqa: E402
from selenium.webdriver.firefox.service import Service  # noqa: E402
from selenium.webdriver.support.ui import WebDriverWait  # noqa: E402

DIST = pathlib.Path(__file__).resolve().parents[1] / "frontend" / "dist"
FIREFOX, GECKO = shutil.which("firefox"), shutil.which("geckodriver")
pytestmark = pytest.mark.skipif(not (FIREFOX and GECKO and (DIST / "index.html").exists()), reason="needs firefox, geckodriver and a built frontend/dist")


@pytest.fixture(scope="module")
def base_url():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DIST))
    handler.log_message = lambda *a, **k: None
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/?sample"
    srv.shutdown()


def make_driver(reduced=False, width=1100, height=700):
    o = Options()
    o.add_argument("-headless")
    o.binary_location = FIREFOX
    if reduced:
        o.set_preference("ui.prefersReducedMotion", 1)
    d = webdriver.Firefox(options=o, service=Service(GECKO))
    d.set_window_size(width, height)
    return d


@pytest.fixture(scope="module")
def normal(base_url):
    d = make_driver()
    d.get(base_url)
    WebDriverWait(d, 20).until(lambda x: x.find_elements(By.CSS_SELECTOR, ".card"))
    yield d
    d.quit()


@pytest.fixture(scope="module")
def reduced(base_url):
    d = make_driver(reduced=True)
    d.get(base_url)
    WebDriverWait(d, 20).until(lambda x: x.find_elements(By.CSS_SELECTOR, ".card"))
    yield d
    d.quit()


SAMPLE_JS = """
const [sel, ms, step, prop, done] = arguments; const out = []; const t0 = performance.now();
const read = () => { const el = document.querySelector(sel); return el ? (prop === 'text' ? el.textContent : getComputedStyle(el)[prop]) : null; };
const id = setInterval(() => { out.push(read()); if (performance.now() - t0 > ms) { clearInterval(id); done(out); } }, step);
"""


def sample(d, selector, ms=1600, step=40, prop="opacity"):
    d.set_script_timeout(ms / 1000 + 10)
    return d.execute_async_script(SAMPLE_JS, selector, ms, step, prop)


def test_cards_below_the_fold_are_hidden_until_scrolled_to_then_fade_in(normal):
    normal.execute_script("window.scrollTo(0, 0)")
    time.sleep(0.5)
    cards = normal.find_elements(By.CSS_SELECTOR, ".card")
    assert len(cards) >= 5
    last = cards[-1]
    assert last.get_attribute("data-reveal") is not None
    assert "is-in" not in last.get_attribute("class") and normal.execute_script("return getComputedStyle(arguments[0]).opacity", last) == "0"
    normal.execute_script("arguments[0].setAttribute('id','probe'); arguments[0].scrollIntoView({block:'center'})", last)
    values = [float(v) for v in sample(normal, "#probe", ms=1700)]
    assert min(values) < 0.95, f"the card never looked mid-fade: {values}"
    assert values[-1] == 1.0 and "is-in" in last.get_attribute("class")
    assert values[0] <= values[-1] and any(0.0 < v < 1.0 for v in values), "opacity should pass through intermediate values (an actual transition)"


def test_kpi_numbers_count_up_from_zero(normal):
    for tab in ("Definition of done", "Results"):  # remount the KPI strip so the count-up restarts
        normal.find_element(By.XPATH, f"//button[@role='tab'][normalize-space()='{tab}']").click()
        time.sleep(0.4)
    texts = sample(normal, ".kpi b", ms=1300, step=30, prop="text")
    nums = [int("".join(c for c in t if c.isdigit()) or 0) for t in texts if t and t[0].isdigit()]
    assert nums and nums[0] < nums[-1] and nums[-1] == 17, nums[:6] + nums[-3:]
    assert nums == sorted(nums), "the count must rise monotonically"


def test_hero_words_use_the_focus_in_animation(normal):
    names = normal.execute_script("return [...document.querySelectorAll('.hero-word')].map(e => getComputedStyle(e).animationName)")
    assert len(names) == 3 and set(names) == {"hero-focus"}


def test_charts_mount_lazily_as_you_scroll(normal):
    normal.find_element(By.XPATH, "//button[@role='tab'][normalize-space()='Results']").click()
    time.sleep(0.5)
    normal.execute_script("window.scrollTo(0, 0)")
    time.sleep(0.8)
    before = len(normal.find_elements(By.CSS_SELECTOR, ".recharts-wrapper"))
    skeletons = len(normal.find_elements(By.CSS_SELECTOR, ".skeleton"))
    normal.execute_script("window.scrollTo(0, document.body.scrollHeight)")
    time.sleep(1.5)
    normal.execute_script("window.scrollTo(0, document.body.scrollHeight / 2)")
    time.sleep(1.0)
    normal.execute_script("window.scrollTo(0, document.body.scrollHeight)")
    time.sleep(1.5)
    after = len(normal.find_elements(By.CSS_SELECTOR, ".recharts-wrapper"))
    assert skeletons >= 1 and before < after, (before, after, skeletons)


def test_timeline_bars_have_a_staggered_grow_animation(normal):
    normal.execute_script("document.querySelector('svg.timeline').scrollIntoView({block:'center'})")
    time.sleep(1.5)
    info = normal.execute_script("return [...document.querySelectorAll('.tl-bar')].map(e => [getComputedStyle(e).animationName, getComputedStyle(e).animationDelay])")
    assert info and {n for n, _ in info} == {"bar-grow"}
    assert len({d for _, d in info}) > 1, "bars should start at different times (playback in time order)"


def test_everything_is_visible_at_once_with_reduced_motion(reduced):
    assert reduced.execute_script("return matchMedia('(prefers-reduced-motion: reduce)').matches") is True
    ops = reduced.execute_script("return [...document.querySelectorAll('.card')].map(e => [getComputedStyle(e).opacity, e.classList.contains('is-in')])")
    assert ops and all(o == "1" and seen for o, seen in ops), ops
    assert set(reduced.execute_script("return [...document.querySelectorAll('.hero-word')].map(e => getComputedStyle(e).animationName)")) == {"none"}
    assert len(reduced.find_elements(By.CSS_SELECTOR, ".recharts-wrapper")) >= 5 and not reduced.find_elements(By.CSS_SELECTOR, ".skeleton")
    kpi = [t for t in sample(reduced, ".kpi b", ms=300, step=30, prop="text") if t]
    assert set(kpi) == {kpi[0]} and kpi[0].startswith("17")  # final value from the first frame: no count-up


def test_no_horizontal_overflow_on_a_phone(base_url):
    d = make_driver(width=390, height=800)
    try:
        d.get(base_url)
        WebDriverWait(d, 20).until(lambda x: x.find_elements(By.CSS_SELECTOR, ".card"))
        time.sleep(1.5)
        for tab in ("Results", "Definition of done", "Report", "Plan"):
            d.find_element(By.XPATH, f"//button[@role='tab'][normalize-space()='{tab}']").click()
            time.sleep(0.8)
            over = d.execute_script("return document.documentElement.scrollWidth - window.innerWidth")
            assert over <= 1, f"{tab}: page is {over}px wider than the phone viewport"
    finally:
        d.quit()
