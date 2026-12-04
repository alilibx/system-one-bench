"""Write one static page per model run and one per pair of ranked models, plus sitemap.xml and the README's badges, into
the assembled site.

Run by .github/workflows/pages.yml after it copies site/ and the results into _site:

    python3 .github/scripts/build_pages.py _site

The numbers follow the main page's rules: the System One Index is the mean accuracy over every text dataset, the Vision
Index over every image dataset, and ranks count only the models the main page charts.
"""
import html
import json
import math
import re
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "_site")
SITE = "https://systemonebench.dev"
R = json.loads((OUT / "results.json").read_text())
V = json.loads((OUT / "results_vision.json").read_text()) if (OUT / "results_vision.json").exists() else {}
V2 = json.loads((OUT / "results_v2.json").read_text()) if (OUT / "results_v2.json").exists() else {}
SIG = json.loads((OUT / "significance.json").read_text()) if (OUT / "significance.json").exists() else {}
LOCK = json.loads((OUT / "data.lock.json").read_text()) if (OUT / "data.lock.json").exists() else {}
M = json.loads((OUT / "meta.json").read_text())
MODELS, SUITES = M["models"], M["suites"]
VSUITES = (M.get("vision") or {}).get("suites", {})
NO_IMAGE = set((M.get("vision") or {}).get("no_image", []))
e = html.escape


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def page_slug(k):
    m = MODELS[k]
    label, maker = slugify(m["label"]), slugify(m["maker"])
    slug = label if label.startswith(maker) else f"{maker}-{label}"
    return f"{slug}-{slugify(m['tag'])}" if m.get("chart") is False and m.get("tag") else slug


runs = [k for k in MODELS if k in R]
charted = [k for k in runs if MODELS[k].get("chart") is not False]
slugs = {k: page_slug(k) for k in runs}
assert len(set(slugs.values())) == len(slugs), f"two runs share a page name: {slugs}"


def val(k, s, key="acc", res=R):
    return (res.get(k) or {}).get("suite:" + s, {}).get(key)


def index(k, lang=None):
    ss = [s for s in SUITES if lang is None or SUITES[s]["lang"] == lang]
    vs = [val(k, s) for s in ss]
    return None if None in vs else 100 * sum(vs) / len(vs)


def vindex(k):
    vs = [val(k, s, res=V) for s in VSUITES]
    return None if not V.get(k) or not vs or None in vs else 100 * sum(vs) / len(vs)


def per1k(k):
    c = R[k].get("cost") or {}
    return None if c.get("usd") is None else 1000 * c["usd"] / c["calls"]


def half_up(x, nd=0):  # the main page rounds with JavaScript, which rounds halves up
    f = 10 ** nd
    return math.floor(x * f + 0.5) / f


fidx = lambda v: f"{half_up(v, 1):.1f}"
fms = lambda v: f"{int(half_up(v)):,} ms"
fpct = lambda v: f"{half_up(v, 1):.1f}%"
fusd = lambda v: "Free" if v == 0 else (f"${v:.3f}" if v < 1 else f"${v:.2f}")
ordinal = lambda n: f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
local = lambda k: MODELS[k]["access"].startswith("Open weights")

text_rank = sorted([k for k in charted if index(k) is not None], key=index, reverse=True)
vision_rank = sorted([k for k in charted if vindex(k) is not None], key=vindex, reverse=True)


def index_without(k):
    """The index without the datasets a model is in-domain on, ranked against every ranked model on those same datasets."""
    ss = [s for s in SUITES if s not in MODELS[k].get("in_domain", [])]
    mean = lambda x: None if any(val(x, s) is None for s in ss) else 100 * sum(val(x, s) for s in ss) / len(ss)
    me, vs = mean(k), [mean(x) for x in text_rank]
    return None if me is None else (me, len(ss), 1 + sum(v is not None and v > me for v in vs), sum(v is not None for v in vs))


def rank_in(get, k, pool):
    vs = [get(x) for x in pool if get(x) is not None]
    me = get(k)
    return None if me is None or not vs else (1 + sum(v > me for v in vs), len(vs), me == max(vs))


# ---------- unusually high scores ----------
# A score is flagged when it's far above what the model's other datasets and every other model's score on this dataset
# predict. Expected scores come from a two-way fit (model strength + dataset difficulty) in log-odds, by Tukey's median
# polish, which the outliers it looks for can't pull towards themselves. A flag needs both a large z (sampling noise of
# the score plus the usual model-by-dataset spread) and a large gap in points. It often means a model trained on that
# dataset or one like it, but it isn't proof, and no flag isn't proof of the opposite.
OUTLIER_Z, OUTLIER_GAP = 3.5, 0.10


def median(xs):
    xs = sorted(xs)
    h = len(xs) // 2
    return 0.0 if not xs else xs[h] if len(xs) % 2 else (xs[h - 1] + xs[h]) / 2


def unusual_scores(suites, res, pool):
    """{(model, dataset): expected accuracy} for every unusually high score."""
    cells = {}
    for k in pool:
        for s in suites:
            m = (res.get(k) or {}).get("suite:" + s)
            if not m or m.get("failed", 0) > 0.1 * m["n"]:  # rejected cases say nothing about skill
                continue
            n = SUITES.get(s, {}).get("cases") or m["n"]
            p = min(max(m["acc"], 0.5 / n), 1 - 0.5 / n)
            cells[(k, s)] = {"x": math.log(p / (1 - p)), "noise": 1 / (n * p * (1 - p)), "acc": m["acc"]}
    resid = {c: v["x"] for c, v in cells.items()}
    row, col = {k: 0.0 for k in pool}, {s: 0.0 for s in suites}
    for _ in range(30):
        for k in pool:
            mk = median([v for c, v in resid.items() if c[0] == k])
            row[k] += mk
            for c in resid:
                if c[0] == k:
                    resid[c] -= mk
        for s in suites:
            ms = median([v for c, v in resid.items() if c[1] == s])
            col[s] += ms
            for c in resid:
                if c[1] == s:
                    resid[c] -= ms
    spread = max((1.4826 * median([abs(v) for v in resid.values()])) ** 2 - median([v["noise"] for v in cells.values()]), 0.0)
    flags = {}
    for (k, s), v in cells.items():
        expected = 1 / (1 + math.exp(-(row[k] + col[s])))
        if resid[(k, s)] / math.sqrt(v["noise"] + spread) >= OUTLIER_Z and v["acc"] - expected >= OUTLIER_GAP:
            flags[(k, s)] = expected
    return flags


FLAGS = unusual_scores(list(SUITES), R, charted)  # text track only: 5 image datasets are too few to fit
flag_text = lambda k, s: (f"{100 * val(k, s):.1f}%, {100 * (val(k, s) - FLAGS[(k, s)]):.0f} points above the {100 * FLAGS[(k, s)]:.0f}% "
                          f"its other datasets predict")


CSS = """
:root { color-scheme: light; --bg: #ffffff; --wash: #f6f6f4; --ink: #161616; --ink-2: #55575c; --muted: #84868b; --rule: #e5e5e2;
  --rule-2: #c8c8c4; --bar: #2a2a2a; --hl: #ffe45e; --hl-ink: #161616;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; --serif: "IBM Plex Serif", Georgia, serif;
  --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace; }
:root[data-theme="dark"] { color-scheme: dark; --bg: #131313; --wash: #1b1b1b; --ink: #ecebe8; --ink-2: #aaa9a5; --muted: #7f7e7a;
  --rule: #2a2a2a; --rule-2: #424242; --bar: #d9d7d2; --hl: #f0d43a; --hl-ink: #131313; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.55 var(--sans); font-variant-numeric: tabular-nums; -webkit-font-smoothing: antialiased; }
a { color: inherit; text-decoration-color: var(--rule-2); text-underline-offset: 3px; text-decoration-thickness: 1px; }
a:hover { text-decoration-color: currentColor; }
code { font: .88em var(--mono); }
:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
.wrap { max-width: 1160px; margin: 0 auto; padding: 0 24px 48px; }
header { position: sticky; top: 0; z-index: 20; background: var(--bg); border-bottom: 1px solid var(--rule); }
.nav-in { max-width: 1160px; margin: 0 auto; padding: 0 24px; height: 52px; display: flex; align-items: center; gap: 28px; }
.mark { display: inline-flex; align-items: center; gap: 9px; font-weight: 600; font-size: 15px; text-decoration: none; white-space: nowrap; }
header nav { display: flex; gap: 20px; font-size: 14px; flex: 1; }
header nav a { color: var(--ink-2); text-decoration: none; }
header nav a:hover { color: var(--ink); }
header nav a:last-of-type { margin-left: auto; }
.theme { display: inline-grid; place-items: center; width: 32px; height: 32px; background: none; border: 1px solid var(--rule-2); border-radius: 2px; cursor: pointer; color: var(--ink-2); }
.theme:hover { color: var(--ink); border-color: var(--ink); }
.eyebrow { font-size: 13px; color: var(--muted); margin: 44px 0 10px; }
h1 { font: 400 clamp(30px, 4vw, 44px)/1.08 var(--serif); letter-spacing: -.02em; margin: 44px 0 14px; display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
.eyebrow + h1 { margin-top: 0; }
h2 { font: 400 22px/1.2 var(--serif); letter-spacing: -.01em; margin: 48px 0 10px; }
.lede { color: var(--ink-2); max-width: 68ch; margin: 0; font-size: 16px; }
.logo { flex: none; display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: 3px; background: #fff; box-shadow: 0 0 0 1px var(--rule); vertical-align: -4px; margin-right: 8px; }
.logo img { width: 14px; height: 14px; object-fit: contain; display: block; }
.logo.mono { background: var(--wash); color: var(--ink-2); font: 500 9px/1 var(--sans); }
h1 .logo { width: 40px; height: 40px; border-radius: 4px; margin: 0; } h1 .logo img { width: 28px; height: 28px; } h1 .logo.mono { font-size: 15px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 0 32px; margin-top: 32px; border-bottom: 1px solid var(--rule); }
.tile { border-top: 1px solid var(--rule); padding: 12px 0 14px; min-width: 0; }
.tile .k { font-size: 13px; color: var(--muted); }
.tile .v { font: 500 26px/1.2 var(--sans); letter-spacing: -.02em; margin-top: 4px; overflow-wrap: anywhere; }
.tile .c { font-size: 13px; color: var(--ink-2); margin-top: 2px; }
.card { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th { font: 500 13px/1.3 var(--sans); color: var(--ink-2); text-align: right; padding: 10px 12px 8px; white-space: nowrap; border-bottom: 1px solid var(--ink); }
td { padding: 9px 12px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; font-size: 14px; }
th:first-child, td:first-child { text-align: left; padding-left: 0; }
td:last-child, th:last-child { padding-right: 0; }
td.m, th.m { text-align: left; }
td.best { font-weight: 600; }
td small, .na { color: var(--muted); }
td small { font-size: 13px; }
dl { display: grid; grid-template-columns: max-content 1fr; margin: 0; font-size: 14px; border-top: 1px solid var(--ink); }
dt, dd { margin: 0; padding: 7px 0; border-bottom: 1px solid var(--rule); }
dt { color: var(--muted); padding-right: 32px; } dd { overflow-wrap: anywhere; }
.links { display: flex; flex-wrap: wrap; gap: 6px; list-style: none; padding: 0; margin: 0; }
.links a { display: inline-block; border: 1px solid var(--rule); border-radius: 2px; padding: 3px 9px; font-size: 13px; color: var(--ink-2); text-decoration: none; }
.links a:hover { border-color: var(--ink); color: var(--ink); }
.note { color: var(--ink-2); font-size: 14px; max-width: 80ch; }
footer { margin-top: 72px; padding-top: 18px; border-top: 1px solid var(--ink); color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 6px 22px; }
footer a { color: var(--ink-2); text-decoration: none; } footer a:hover { color: var(--ink); text-decoration: underline; }
@media (max-width: 620px) { .wrap, .nav-in { padding-left: 16px; padding-right: 16px; } .nav-in { gap: 16px; } header nav { justify-content: flex-end; gap: 14px; } header nav a:not(:nth-child(3)):not(:last-of-type) { display: none; } header nav a:last-of-type { margin-left: 0; } }
"""
# The same cookieless page-view counter as the main page (see site/index.html).
ANALYTICS = """<script async src="https://us-assets.i.posthog.com/static/array.js" onload="posthog.init('phc_yCVgdaCDPPpPV77usF3Ar7FmwDY23xfCJaDN7hHSQprt', {api_host: 'https://us.i.posthog.com', cookieless_mode: 'always', person_profiles: 'identified_only', autocapture: false, disable_session_recording: true, capture_pageleave: true})"></script>"""
LOGOS = M.get("logos", {})


def logo(k):
    """The maker's logo on a white tile, or a monogram."""
    mk = MODELS[k]["maker"]
    if mk in LOGOS:
        return f'<span class="logo" title="{e(mk)}"><img src="/{e(LOGOS[mk])}" alt="" loading="lazy"></span>'
    w = mk.split()
    return f'<span class="logo mono" aria-hidden="true">{e((w[0][0] + w[1][0] if len(w) > 1 else w[0][:2]).upper())}</span>'
MARK = '<svg width="22" height="22" viewBox="0 0 26 26" aria-hidden="true"><rect x="1" y="7" width="24" height="12" rx="6" fill="none" stroke="currentColor" stroke-width="2"/><rect x="4" y="10" width="13" height="6" rx="3" fill="currentColor"/></svg>'


def page(path, title, description, body):
    url = f"{SITE}/{path}"
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title>
<meta name="description" content="{e(description)}">
<link rel="canonical" href="{url}">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<meta property="og:type" content="article">
<meta property="og:site_name" content="System One Bench">
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(description)}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{SITE}/og.png">
<meta name="twitter:card" content="summary_large_image">
{ANALYTICS}
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@400;500&display=swap" rel="stylesheet">
<script>(function(){{var t=null;try{{t=localStorage.getItem("theme");}}catch(e){{}}if(t!=="light"&&t!=="dark")t=window.matchMedia&&matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";document.documentElement.dataset.theme=t;}})();</script>
<style>{CSS}</style>
</head>
<body>
<header><div class="nav-in"><a class="mark" href="/">{MARK}System One Bench</a><nav><a href="/#leaderboard">Leaderboard</a><a href="/#v1-vs-v2">v1 vs v2</a><a href="/blog/">Blog</a><a href="/benchmarks/">v1 Archive</a><a href="https://github.com/alilibx/system-one-bench">GitHub</a></nav><button class="theme" id="theme" type="button" aria-label="Switch between light and dark"><svg width="15" height="15" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="7.2" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M9 1.8a7.2 7.2 0 0 1 0 14.4z" fill="currentColor"/></svg></button></div></header>
<div class="wrap">
{body}
<footer><a href="/">v2.0 Leaderboard</a><a href="/blog/">Blog</a><a href="/results_v2.json">results_v2.json</a><a href="/results.json">v1 results.json</a><a href="https://github.com/alilibx/system-one-bench/blob/main/CONTRIBUTING.md">Rules</a><a href="https://github.com/alilibx/system-one-bench/releases">Releases</a><a href="https://github.com/alilibx/system-one-bench">GitHub</a><a href="https://www.linkedin.com/company/system-one-bench/">LinkedIn</a><span>Results CC BY 4.0</span></footer>
</div>
<script>document.getElementById("theme").addEventListener("click",function(){{var r=document.documentElement;r.dataset.theme=r.dataset.theme==="dark"?"light":"dark";try{{localStorage.setItem("theme",r.dataset.theme);}}catch(e){{}}}});</script>
</body>
</html>
"""
    dest = OUT / path / "index.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(doc)
    return url


def tile(k, v, c=""):
    return f'<div class="tile"><div class="k">{e(k)}</div><div class="v">{v}</div><div class="c">{c}</div></div>'


def rank_text(r):
    return f"{ordinal(r[0])} of {r[1]}" if r else ""


def model_page(k):
    m, r = MODELS[k], R[k]
    idx, vi = index(k), vindex(k)
    tr = rank_in(index, k, text_rank) if k in charted else None
    vr = rank_in(vindex, k, vision_rank) if k in charted else None
    lat = r.get("latency_ms")
    in_domain = m.get("in_domain", [])
    wo = index_without(k) if in_domain else None
    tiles = [
        tile("System One Index", fidx(idx) if idx is not None else '<span class="na">–</span>',
             rank_text(tr) if tr else ("Ran only some datasets" if idx is None else "Kept for reference")),
        tile("English", fidx(index(k, "English")) if index(k, "English") is not None else "–"),
        tile("Arabic", fidx(index(k, "Arabic")) if index(k, "Arabic") is not None else "–"),
        tile("Vision Index", fidx(vi) if vi is not None else '<span class="na">–</span>',
             rank_text(vr) if vr else ("No image input" if k in NO_IMAGE else "Not run on images")),
        *([tile("Without in-domain datasets", fidx(wo[0]), f"{ordinal(wo[2])} of {wo[3]} on the same {wo[1]} datasets")] if wo else []),
        tile("Calibration error", fpct(100 * r["all"]["ece"]), "Lower is better"),
        tile("Median latency", fms(lat["p50"]) if lat else "–", "Local, not comparable" if local(k) else f"95th percentile {fms(lat['p95'])}" if lat else ""),
        tile("Cost per 1,000 calls", fusd(per1k(k)) if per1k(k) is not None else ("Local" if local(k) else "–"), m.get("cost_basis", "As billed")),
    ]
    rows = []
    for s, sm in SUITES.items():
        a = val(k, s)
        if a is None:
            continue
        rk = rank_in(lambda x: val(x, s), k, charted) if k in charted else None
        best = max(val(x, s) for x in charted if val(x, s) is not None)
        rows.append(f'<tr><td>{e(sm["label"])} <small>{e(sm["lang"])}{", in-domain" if s in in_domain else ""}{", unusually high" if (k, s) in FLAGS else ""}</small></td><td{" class=best" if rk and rk[2] else ""}>{100 * a:.1f}</td>'
                    f'<td>{rank_text(rk)}</td><td>{100 * best:.1f}</td><td>{fpct(100 * val(k, s, "ece"))}</td></tr>')
    vrows = []
    for s, sm in VSUITES.items():
        a = val(k, s, res=V)
        if a is None:
            continue
        pool = [x for x in charted if val(x, s, res=V) is not None]
        rk = rank_in(lambda x: val(x, s, res=V), k, pool) if k in charted else None
        vrows.append(f'<tr><td>{e(sm["label"])}</td><td{" class=best" if rk and rk[2] else ""}>{100 * a:.1f}</td><td>{rank_text(rk)}</td>'
                     f'<td>{100 * max(val(x, s, res=V) for x in pool):.1f}</td><td>{fpct(100 * val(k, s, "ece", V))}</td></tr>')
    head = "<tr><th>Dataset</th><th>Accuracy</th><th>Rank</th><th>Best on the board</th><th>Calibration error</th></tr>"
    others = [x for x in text_rank if x != k] if k in text_rank else []
    compare = "".join(f'<li><a href="/compare/{pair_slug(k, x)}/">vs {e(MODELS[x]["label"])}</a></li>' for x in others)
    scores = []
    if idx is not None:
        scores.append(f"{fidx(idx)} on the System One Index" + (f" ({rank_text(tr)})" if tr else ""))
    if vi is not None:
        scores.append(f"{fidx(vi)} on the Vision Index" + (f" ({rank_text(vr)})" if vr else ""))
    if not scores:
        scores = [f"{fidx(index(k, lang))} on the {lang} datasets, the only ones it ran" for lang in ("English", "Arabic") if index(k, lang) is not None]
    reference = m.get("chart") is False
    description = f"{m['label']} by {m['maker']}" + (f" scores {' and '.join(scores)}" if scores else " ran some of the datasets") + \
        f". Calibration error {fpct(100 * r['all']['ece'])}" + (f", median latency {fms(lat['p50'])}" if lat and not local(k) and not reference else "") + \
        (". An earlier run, kept for reference." if reference else ".") + \
        (f" {len(in_domain)} of the datasets it ran are in-domain: it trained on another split of them." if in_domain else "")
    body = f"""<p class="eyebrow">{e(m['maker'])}, {e(m['access'])}</p>
<h1>{logo(k)}{e(m['label'])}</h1>
<p class="lede">{e(description)}</p>
<div class="tiles">{''.join(tiles)}</div>
<h2>Text datasets</h2><div class="card"><table>{head}{''.join(rows)}</table></div>
{f'<h2>Image datasets</h2><div class="card"><table>{head}{"".join(vrows)}</table></div>' if vrows else ''}
<h2>This run</h2>
<dl><dt>Model id</dt><dd><code>{e(m['slug'])}</code></dd><dt>Runs on</dt><dd>{e(m['access'])}</dd><dt>Run date</dt><dd>{e(m['run'])}</dd>
<dt>Latency</dt><dd>{e(m['latency'])}</dd><dt>Questions</dt><dd>{r['all']['n']:,}, {r['all'].get('failed', 0):,} failed (counted wrong)</dd></dl>
{f'<p class="note"><b>In-domain:</b> {e(", ".join(SUITES[s]["label"] for s in in_domain))}. {e(m.get("in_domain_source", ""))} We test a different split. The System One Index counts all {len(SUITES)} datasets for every model.</p>' if in_domain else ''}
{f'<p class="note">{e(m["note"])}</p>' if m.get('note') else ''}
{f'<p class="note"><b>Unusually high:</b> {e("; ".join(f"{SUITES[s]['label']}, {flag_text(k, s)}" for s in SUITES if (k, s) in FLAGS))}. A score this far above a model’s other results often means it trained on that dataset or one like it. It isn’t proof, and the score still counts.</p>' if any(x == k for x, _ in FLAGS) else ''}
{f'<h2>Compare</h2><ul class="links">{compare}</ul>' if compare else ''}
<p class="note">Ranks count the models charted on the <a href="/">leaderboard</a>. Every model gets the same cases and the same request, under the <a href="https://github.com/alilibx/system-one-bench/blob/main/CONTRIBUTING.md">benchmark rules</a>.</p>"""
    return page(f"models/{slugs[k]}", f"{m['label']} ({m['maker']}): System One Bench results", description, body)


def pair_slug(a, b):
    return "-vs-".join(sorted([slugs[a], slugs[b]]))


def compare_page(a, b):
    a, b = sorted([a, b], key=lambda x: slugs[x])
    ma, mb = MODELS[a], MODELS[b]
    wins = {a: 0, b: 0, None: 0}
    rows = []
    for s, sm in SUITES.items():
        x, y = val(a, s), val(b, s)
        w = a if x > y else b if y > x else None
        wins[w] += 1
        rows.append(f'<tr><td>{e(sm["label"])} <small>{e(sm["lang"])}</small></td><td{" class=best" if w == a else ""}>{100 * x:.1f}</td><td{" class=best" if w == b else ""}>{100 * y:.1f}</td></tr>')
    vrows = []
    for s, sm in VSUITES.items():
        x, y = val(a, s, res=V), val(b, s, res=V)
        if x is None and y is None:
            continue
        cell = lambda v, o: '<td class="na">–</td>' if v is None else f'<td{" class=best" if o is not None and v > o else ""}>{100 * v:.1f}</td>'
        vrows.append(f'<tr><td>{e(sm["label"])}</td>{cell(x, y)}{cell(y, x)}</tr>')

    def line(name, fa, fb, lower=False):
        x, y = fa, fb
        best = None if x is None or y is None or x[0] == y[0] else (a if (x[0] < y[0]) == lower else b)
        c = lambda v, k: '<td class="na">–</td>' if v is None else f'<td{" class=best" if best == k else ""}>{v[1]}</td>'
        return f"<tr><td>{name}</td>{c(x, a)}{c(y, b)}</tr>"

    num = lambda f, fmt: (lambda k: None if f(k) is None else (f(k), fmt(f(k))))
    lat = lambda k: None if local(k) or not R[k].get("latency_ms") else R[k]["latency_ms"]["p50"]
    summary_rows = "".join([
        line("System One Index", num(index, fidx)(a), num(index, fidx)(b)),
        line("English", num(lambda k: index(k, "English"), fidx)(a), num(lambda k: index(k, "English"), fidx)(b)),
        line("Arabic", num(lambda k: index(k, "Arabic"), fidx)(a), num(lambda k: index(k, "Arabic"), fidx)(b)),
        line("Vision Index", num(vindex, fidx)(a), num(vindex, fidx)(b)),
        line("Calibration error", num(lambda k: 100 * R[k]["all"]["ece"], fpct)(a), num(lambda k: 100 * R[k]["all"]["ece"], fpct)(b), lower=True),
        line("Median latency", num(lat, fms)(a), num(lat, fms)(b), lower=True),
        line("Cost per 1,000 calls", num(per1k, fusd)(a), num(per1k, fusd)(b), lower=True),
    ])
    n = len(SUITES)
    verdict = (f"{ma['label']} scores {fidx(index(a))} and {mb['label']} {fidx(index(b))} on the System One Index. "
               f"{ma['label']} is more accurate on {wins[a]} of {n} text datasets, {mb['label']} on {wins[b]}"
               + (f", and {wins[None]} are tied." if wins[None] else "."))
    head = f"<tr><th></th><th>{e(ma['label'])}</th><th>{e(mb['label'])}</th></tr>"
    body = f"""<p class="eyebrow">Head to head</p>
<h1>{e(ma['label'])} vs {e(mb['label'])}</h1>
<p class="lede">{e(verdict)} Same cases, same request, same scorer.</p>
<h2>Overall</h2><div class="card"><table>{head}{summary_rows}</table></div>
<h2>Text datasets, accuracy</h2><div class="card"><table>{head}{''.join(rows)}</table></div>
{f'<h2>Image datasets, accuracy</h2><div class="card"><table>{head}{"".join(vrows)}</table></div>' if vrows else ''}
<p class="note">Model pages: <a href="/models/{slugs[a]}/">{e(ma['label'])}</a>, <a href="/models/{slugs[b]}/">{e(mb['label'])}</a>. Latency for timed API models is the median per call from a single cloud server with 8 calls in flight.</p>"""
    return page(f"compare/{pair_slug(a, b)}", f"{ma['label']} vs {mb['label']}: System One Bench", verdict, body)


# ---------- one page per benchmark, and a hub of every benchmark's leader ----------
# A leader is only called a leader when its lead is larger than sampling noise. Two accuracies are "tied" when their
# difference is within 1.96 standard errors of the difference, treating the two runs as independent samples. Every
# model answers the same cases, so this overstates the noise and errs towards calling a tie, never a lead.
Z = 1.96
BOX = (M.get("vision") or {}).get("box", {})


def bench_slug(s, sm):
    lang = sm.get("lang", "English")
    label = sm["label"]
    return slugify(label if lang == "English" or lang.lower() in label.lower() else f"{lang} {label}")


BENCHES = [{"key": s, "meta": sm, "res": R, "track": "Text", "lang": sm["lang"]} for s, sm in SUITES.items()]
BENCHES += [{"key": s, "meta": sm, "res": V, "track": "Vision", "lang": None} for s, sm in VSUITES.items()]
BENCHES += [{"key": s, "meta": sm, "res": V, "track": "Box", "lang": None} for s, sm in BOX.items()]
for b in BENCHES:
    b["slug"] = bench_slug(b["key"], b["meta"])
assert len({b["slug"] for b in BENCHES}) == len(BENCHES), "two benchmarks share a page name"


def standing(get, se, pool):
    """Rank `pool` by `get`, highest first, and say which models are statistically tied with the top one."""
    ks = sorted([k for k in pool if get(k) is not None], key=get, reverse=True)
    if not ks:
        return ks, []
    top = ks[0]
    tied = [k for k in ks[1:] if get(top) - get(k) <= Z * math.hypot(se(top), se(k))]
    return ks, tied


def bench_standing(b):
    s, res = b["key"], b["res"]
    get = lambda k: val(k, s, res=res)
    n = lambda k: b["meta"].get("cases") or val(k, s, "n", res)  # typed-decisions: 5 questions share a case
    se = lambda k: math.sqrt(max(get(k) * (1 - get(k)), 1e-9) / n(k))
    ks, tied = standing(get, se, charted)
    return ks, tied, get, se


def index_standing(f, suites, res):
    """The same tie rule for an index, the mean of independent per-dataset accuracies."""
    def se(k):
        parts = [val(k, s, res=res) for s in suites]
        ns = [(SUITES.get(s) or VSUITES.get(s) or {}).get("cases") or val(k, s, "n", res) for s in suites]
        return 100 * math.sqrt(sum(p * (1 - p) / m for p, m in zip(parts, ns))) / len(suites)
    return standing(f, se, charted)


def lead_text(ks, tied, get, scale=100):
    """One sentence on who leads and by how much, honest about ties."""
    if not ks:
        return "No model has run this benchmark yet."
    top = MODELS[ks[0]]["label"]
    if len(ks) == 1:
        return f"{top} is the only model on this benchmark so far."
    gap = scale * (get(ks[0]) - get(ks[1]))
    if not tied:
        return f"{top} leads by {gap:.1f} points over {MODELS[ks[1]]['label']}, more than sampling noise."
    if gap == 0:
        return f"{top} and {MODELS[ks[1]]['label']} share the top score" + (f", and {len(tied) - 1} more are within sampling noise." if len(tied) > 1 else ".")
    others = f"{MODELS[tied[0]]['label']}" + (f" and {len(tied) - 1} more" if len(tied) > 1 else "")
    return f"{top} has the top score, {gap:.1f} points ahead of {MODELS[ks[1]]['label']}, but {others} {'is' if len(tied) == 1 else 'are'} within sampling noise: a statistical tie for first."


BENCH_CSS = """<style>
.bar { position: relative; height: 14px; min-width: 140px; background: linear-gradient(var(--rule), var(--rule)) left center / 100% 1px no-repeat; }
.bar b { position: absolute; top: 6px; height: 2px; background: var(--ink-2); }
.bar i { position: absolute; top: 3px; width: 8px; height: 8px; margin-left: -4px; border-radius: 50%; background: var(--ink); }
.tag { display: inline-block; font-size: 11.5px; line-height: 1.5; padding: 0 5px; border-radius: 2px; border: 1px solid var(--rule-2); color: var(--ink-2); margin-left: 6px; vertical-align: 1px; }
.tag.lead { border-color: var(--ink); color: var(--ink); }
.tag.flag, .grid .flag { background: var(--hl); border-color: var(--hl); color: var(--hl-ink); }
td.m a { text-decoration: none; font-weight: 500; } td.m a:hover { text-decoration: underline; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 0 32px; border-top: 1px solid var(--ink); }
.grid a.tile { text-decoration: none; display: block; border-top: 0; border-bottom: 1px solid var(--rule); }
.grid a.tile:hover .who { text-decoration: underline; text-underline-offset: 3px; }
.grid .who { font: 500 16px/1.3 var(--sans); margin-top: 6px; display: flex; align-items: center; }
.grid .c b { color: var(--ink); font-weight: 600; }
.grid .flag { display: inline-block; font-size: 11.5px; margin-top: 6px; border-radius: 2px; padding: 0 5px; }
</style>"""


def bench_page(b):
    sm, s, res, track = b["meta"], b["key"], b["res"], b["track"]
    ks, tied, get, se = bench_standing(b)
    n = val(ks[0], s, "n", res) if ks else 0
    lead = lead_text(ks, tied, get)
    if ks and (ks[0], s) in FLAGS:
        lead += f" But its score is unusually high for {MODELS[ks[0]]['label']}: {flag_text(ks[0], s)}."
    flagged = [k for k in ks if (k, s) in FLAGS]
    in_domain = [k for k in ks if s in MODELS[k].get("in_domain", [])]
    hi = max([100 * get(k) + 100 * Z * se(k) for k in ks] + [100]) if ks else 100
    rows = []
    for i, k in enumerate(ks):
        a, m = get(k), MODELS[k]
        lo_ci, hi_ci = max(0.0, a - Z * se(k)), min(1.0, a + Z * se(k))
        tag = '<span class="tag lead">Leader</span>' if i == 0 else '<span class="tag lead">Tied for 1st</span>' if k in tied else ""
        tag += '<span class="tag">in-domain</span>' if k in in_domain else ""
        tag += f'<span class="tag flag" title="{e(flag_text(k, s))}">unusually high</span>' if (k, s) in FLAGS else ""
        extra = (f'<td>{val(k, s, "mean_iou", res):.2f}</td>' if track == "Box"
                 else f'<td>{100 * val(k, s, "macro_f1", res):.1f}</td>')
        rows.append(
            f'<tr><td>{1 + sum(get(x) > a for x in ks)}</td>'
            f'<td class="m">{logo(k)}<a href="/models/{slugs[k]}/">{e(m["label"])}</a> <small>{e(m["maker"])}</small>{tag}</td>'
            f'<td><b>{100 * a:.1f}</b></td><td><small>{100 * lo_ci:.1f}–{100 * hi_ci:.1f}</small></td>'
            f'<td><div class="bar"><b style="left:{100 * lo_ci / hi * 100:.2f}%;width:{100 * (hi_ci - lo_ci) / hi * 100:.2f}%"></b><i style="left:{100 * a / hi * 100:.2f}%"></i></div></td>'
            f'{extra}<td>{fpct(100 * val(k, s, "ece", res))}</td><td>{val(k, s, "failed", res) or 0}</td></tr>')
    acc_head = "Right (IoU ≥ 0.5)" if track == "Box" else "Accuracy"
    extra_head = "Mean IoU" if track == "Box" else "Macro-F1"
    head = f"<tr><th>Rank</th><th class=m>Model</th><th>{acc_head}</th><th>95% interval</th><th></th><th>{extra_head}</th><th>Calibration error</th><th>Failed</th></tr>"
    baseline = []
    if sm.get("constant") is not None:
        baseline = [tile("Best constant answer", f"{100 * sm['constant']:.1f}", "Always giving the most common label"),
                    tile("Random guess", f"{100 * sm['chance']:.1f}", "Uniform over the options")]
    tiles = [tile("Leader" if not tied else "Top score", e(MODELS[ks[0]]["label"]) if ks else "–",
                  f"{100 * get(ks[0]):.1f}" + (f", tied with {len(tied)} within noise" if tied else "") if ks else ""),
             tile("Lead over 2nd", f"{100 * (get(ks[0]) - get(ks[1])):.1f}" if len(ks) > 1 else "–", "Points of accuracy"),
             tile("Models", str(len(ks)), "Charted on the leaderboard"),
             tile("Cases" if not sm.get("cases") else "Questions", f"{n:,}", f"{sm['cases']} cases" if sm.get("cases") else ""),
             *baseline]
    where = {"Text": f"Text track, {b['lang']}", "Vision": "Vision track", "Box": "Vision track, box questions"}[track]
    counts = {"Text": f"It counts towards the System One Index" + (f" and its {b['lang']} sub-index." if b["lang"] in ("English", "Arabic") else "."),
              "Vision": "It counts towards the Vision Index.", "Box": "Box questions are scored apart and stay out of the Vision Index."}[track]
    source = f'<a href="https://huggingface.co/datasets/{e(sm["source"])}">{e(sm["source"])}</a>, {e(sm["split"])} split' if sm.get("source") else "–"
    description = f"{sm['label']}: {sm['task']}. {lead}"
    body = f"""{BENCH_CSS}<p class="eyebrow"><a href="/benchmarks/">Benchmarks</a> / {e(where)}</p>
<h1>{e(sm['label'])}</h1>
<p class="lede">{e(sm['task'])}. {e(lead)}</p>
<div class="tiles">{''.join(tiles)}</div>
<h2>Leaderboard</h2>
<div class="card"><table>{head}{''.join(rows)}</table></div>
<p class="note">The dot is accuracy; the line through it is the 95% interval for {n:,} {"questions over " + str(sm["cases"]) + " cases, counted as " + str(sm["cases"]) + " samples" if sm.get("cases") else "cases"}. <b>Tied for 1st</b> marks every model whose gap to the leader is within sampling noise (1.96 standard errors of the difference, treating the runs as independent). A failed call counts as wrong.{" <b>In-domain</b> models trained on another split of this dataset, by their maker's own account." if in_domain else ""}{" <b>Unusually high</b> marks a score far above what that model's other datasets, and every other model's score here, predict (hover for the numbers). It often means the model trained on this dataset or one like it; it isn't proof, and the score still counts." if flagged else ""}</p>
<h2>About this benchmark</h2>
<dl><dt>Question</dt><dd>{e(sm['task'])}</dd><dt>Source</dt><dd>{source}</dd><dt>Sample</dt><dd>{e(sm.get('sample', '–'))}</dd>
<dt>Pinned</dt><dd>Every source is pinned to an exact commit, and the cases are frozen by hash in <a href="https://github.com/alilibx/system-one-bench/blob/main/data.lock.json">data.lock.json</a>.</dd></dl>
<p class="note">{e(counts)} Every model gets the same cases and the same request, under the <a href="https://github.com/alilibx/system-one-bench/blob/main/CONTRIBUTING.md">benchmark rules</a>.</p>"""
    return page(f"benchmarks/{b['slug']}", f"{sm['label']} leaderboard: System One Bench", description, body)


def hub_page():
    def card(href, label, sub, ks, tied, get, scale=100, flag=False):
        if not ks:
            return ""
        status = (f"leads by <b>{scale * (get(ks[0]) - get(ks[1])):.1f}</b>" if len(ks) > 1 and not tied
                  else f"tied with {e(MODELS[tied[0]]['label'])}" + (f" and {len(tied) - 1} more" if len(tied) > 1 else "") if tied
                  else "the only model so far")
        return (f'<a class="tile" href="{href}"><div class="k">{e(label)}, {e(sub)}</div>'
                f'<div class="who">{logo(ks[0])}{e(MODELS[ks[0]]["label"])}</div>'
                f'<div class="c"><b>{scale * get(ks[0]):.1f}</b>, {status}, {len(ks)} model{"s" if len(ks) != 1 else ""}</div>'
                + (f'<div class="flag">Unusually high for this model</div>' if flag else "") + "</a>")

    tk, tt = index_standing(index, list(SUITES), R)
    idx_cards = [card("/#index", "System One Index", f"{len(SUITES)} text datasets", tk, tt, index, 1)]
    for lang in ("English", "Arabic"):
        f = lambda k, lang=lang: index(k, lang)
        lk, lt = index_standing(f, [s for s in SUITES if SUITES[s]["lang"] == lang], R)
        idx_cards.append(card("/#index", f"{lang} sub-index", f"{sum(SUITES[s]['lang'] == lang for s in SUITES)} datasets", lk, lt, f, 1))
    if VSUITES:
        vk, vt = index_standing(vindex, list(VSUITES), V)
        idx_cards.append(card("/#vision", "Vision Index", f"{len(VSUITES)} image datasets", vk, vt, vindex, 1))
    groups = []
    for title, pick in [*[(f"Text, {lang}", lambda b, lang=lang: b["track"] == "Text" and b["lang"] == lang) for lang in M["languages"]],
                        ("Vision", lambda b: b["track"] in ("Vision", "Box"))]:
        cards = []
        for b in filter(pick, BENCHES):
            ks, tied, get, _ = bench_standing(b)
            cards.append(card(f"/benchmarks/{b['slug']}/", b["meta"]["label"], b["meta"]["task"], ks, tied, get,
                              flag=bool(ks) and (ks[0], b["key"]) in FLAGS))
        if any(cards):
            groups.append(f'<h2>{e(title)}</h2><div class="grid">{"".join(cards)}</div>')
    ties = sum(1 for b in BENCHES if bench_standing(b)[1])
    description = (f"The leader of every System One Bench benchmark: {len(BENCHES)} datasets and {len(idx_cards)} indexes. "
                   f"On {ties} of the {len(BENCHES)} datasets, the top score is a statistical tie.")
    body = f"""{BENCH_CSS}<h1>Benchmark leaders</h1>
<p class="lede">{e(description)} A model is only called the leader when its lead is larger than sampling noise; otherwise the card says who it's tied with. Each card opens that benchmark's full leaderboard.</p>
<h2>Indexes</h2><div class="grid">{''.join(idx_cards)}</div>
{''.join(groups)}
<p class="note">Ranks count the {len(charted)} models charted on the <a href="/">leaderboard</a>. Ties use 1.96 standard errors of the difference in accuracy, treating two runs as independent samples, which errs towards calling a tie. <b>Unusually high</b> marks a leader whose score is far above what its other datasets predict, which often means it trained on that dataset or one like it.</p>"""
    return page("benchmarks", "Benchmark leaders: System One Bench", description, body)


# ---------- Editorial Blog (v2.0 launch post & index) ----------
V2_META = {
    "d1_ultra": {"label": "d1-ultra", "maker": "Liquid AI", "v1": "d1_ultra"},
    "d1_2_ultra": {"label": "d1.2-ultra", "maker": "Liquid AI", "v1": None},
    "d1_3_ultra": {"label": "d1.3-ultra", "maker": "Liquid AI", "v1": None},
    "glide": {"label": "GLiDE", "maker": "Fastino", "v1": "glide"},
    "drex_max": {"label": "Drex Max", "maker": "Nace AI", "v1": "drex_max"},
    "drex_v2": {"label": "Drex v2.0", "maker": "Nace AI", "v1": "drex_v2"},
    "msft_d1": {"label": "Microsoft-Decision-1", "maker": "Microsoft", "v1": "msft_d1"},
    "gemini_decision1": {"label": "Gemini Decision 1", "maker": "Google", "v1": "gemini_decision1"},
    "span02": {"label": "Span-02", "maker": "Respan", "v1": "span02"},
    "pplx_v12": {"label": "Decider V1.2", "maker": "Perplexity", "v1": "pplx_v12"},
    "pplx_flash_v12": {"label": "Decider Flash V1.2", "maker": "Perplexity", "v1": "pplx_flash_v12"},
    "jev_114": {"label": "Jev 1.14", "maker": "TypeSafe", "v1": "or_jev_114"},
    "clef": {"label": "Clef", "maker": "Cloudflare", "v1": "clef"},
    "luna": {"label": "GPT-6 Luna Decisions", "maker": "OpenAI", "v1": "luna"},
    "mammoth1": {"label": "Mammoth 1", "maker": "Baseten", "v1": "mammoth1"},
    "elephant1": {"label": "Elephant 1", "maker": "Baseten", "v1": "elephant1"},
    "baseline_gpt4o_mini": {"label": "GPT-4o mini", "maker": "OpenAI", "v1": None, "baseline": True},
    "baseline_gpt41_mini": {"label": "GPT-4.1 mini", "maker": "OpenAI", "v1": None, "baseline": True},
}


def logo_maker(mk):
    if mk in LOGOS:
        return f'<span class="logo" title="{e(mk)}"><img src="/{e(LOGOS[mk])}" alt="" loading="lazy"></span>'
    w = mk.split()
    return f'<span class="logo mono" aria-hidden="true">{e((w[0][0] + w[1][0] if len(w) > 1 else w[0][:2]).upper())}</span>'


BLOG_CSS = """<style>
.post-head { max-width: 72ch; }
.post-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 18px; margin-top: 18px; font-size: 13.5px; color: var(--muted); }
.share-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 20px; }
.share-btn { display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px; font: 500 13px/1.3 var(--sans); color: var(--ink); background: none; border: 1px solid var(--rule-2); border-radius: 2px; text-decoration: none; cursor: pointer; }
.share-btn:hover { border-color: var(--ink); }
.share-btn.pri { background: var(--ink); color: var(--bg); border-color: var(--ink); }
.share-btn.pri:hover { opacity: 0.88; }
.blog-media { margin: 36px 0 0; max-width: 820px; border: 1px solid var(--rule-2); border-radius: 2px; overflow: hidden; background: #131313; }
.blog-media video { display: block; width: 100%; height: auto; aspect-ratio: 16 / 9; }
.blog-media figcaption { padding: 9px 14px; font-size: 13px; color: var(--ink-2); background: var(--wash); border-top: 1px solid var(--rule); }
.prose { max-width: 68ch; font-size: 15.5px; line-height: 1.68; }
.prose p { margin: 16px 0 0; color: var(--ink); }
.prose h2 { margin: 52px 0 12px; padding-top: 20px; border-top: 1px solid var(--rule); }
.prose h3 { font: 500 16px/1.3 var(--sans); margin: 28px 0 8px; color: var(--ink); }
.prose ul { margin: 14px 0 0; padding-left: 20px; }
.prose li { margin: 8px 0; color: var(--ink); }
.prose li b { font-weight: 600; }
.prose blockquote { margin: 22px 0; padding: 10px 18px; border-left: 2px solid var(--ink); background: var(--wash); color: var(--ink-2); font-size: 14.5px; }
.prose pre { margin: 18px 0; padding: 14px 16px; background: var(--wash); border: 1px solid var(--rule-2); border-radius: 2px; overflow-x: auto; font: 12.5px/1.6 var(--mono); }
.wide-block { margin: 24px 0 8px; }
.wide-cap { font-size: 13px; color: var(--muted); margin-top: 10px; max-width: 80ch; }
tr.sep td { padding: 10px 0 6px; text-align: left; font-size: 12px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: var(--muted); border-bottom: 1px solid var(--rule-2); background: var(--wash); padding-left: 10px; }
.hl-cell { background: var(--hl); color: var(--hl-ink); padding: 1px 5px; border-radius: 2px; font-weight: 600; }
.shift-up { color: #0b6e4f; font-weight: 600; }
.shift-dn { color: #b3261a; font-weight: 600; }
.shift-eq { color: var(--muted); }
:root[data-theme="dark"] .shift-up { color: #34d399; }
:root[data-theme="dark"] .shift-dn { color: #ff7b6b; }
.post-list { margin-top: 32px; border-top: 1px solid var(--ink); }
.post-item { display: grid; grid-template-columns: 150px minmax(0, 1fr); gap: 8px 28px; padding: 22px 0; border-bottom: 1px solid var(--rule); text-decoration: none; }
.post-item:hover .post-title { text-decoration: underline; text-underline-offset: 4px; }
.post-date { font-size: 13px; color: var(--muted); padding-top: 4px; }
.post-title { font: 400 24px/1.2 var(--serif); color: var(--ink); letter-spacing: -.01em; }
.post-summary { margin-top: 8px; font-size: 14.5px; color: var(--ink-2); max-width: 66ch; }
.post-tags { margin-top: 10px; font-size: 12.5px; color: var(--muted); }
@media (max-width: 620px) { .post-item { grid-template-columns: 1fr; } }
</style>"""


def blog_pages():
    if not V2:
        return []
    ordered = sorted(V2.keys(), key=lambda k: (V2[k].get("indexes") or {}).get("core_acc") or -1, reverse=True)
    dec_models = [k for k in ordered if not V2_META.get(k, {}).get("baseline")]
    base_models = [k for k in ordered if V2_META.get(k, {}).get("baseline")]
    sig_models = (SIG.get("models") or {})
    eval_lock = ((LOCK.get("splits") or {}).get("eval") or {})
    canary_lock = ((LOCK.get("splits") or {}).get("canary") or {})
    eval_sha = (eval_lock.get("sha256") or "80bb0791faeb")[:12]
    canary_sha = (canary_lock.get("sha256") or "aaef89bde586")[:12]
    n_cases = eval_lock.get("n_cases", 1315)
    n_questions = eval_lock.get("n_questions", 3360)
    n_canary = canary_lock.get("n_cases", 204)

    def v2_row(k):
        d = V2[k]
        ix = d.get("indexes") or {}
        sm = sig_models.get(k) or {}
        m = V2_META.get(k, {"label": k, "maker": "Other"})
        rk = f"{sm['rank_min']}–{sm['rank_max']}" if sm.get("rank_min") is not None else "–"
        opt_flip = (d.get("suite:robustness_order") or {}).get("flip_rate")
        b_flip = (d.get("suite:batch_drift") or {}).get("batch_flip_rate")
        ece = (d.get("all") or {}).get("ece")
        comp = (d.get("all") or {}).get("completion_rate")
        c1 = (d.get("latency_c1_ms") or {}).get("p50")
        cost = (d.get("cost") or {}).get("usd_per_1k_calls")
        comp_note = f' <small>({100 * comp:.1f}% done)</small>' if comp is not None and comp < 0.999 else ""
        return (
            f'<tr>'
            f'<td>{rk}</td>'
            f'<td class="m">{logo_maker(m["maker"])}<b>{e(m["label"])}</b> <small>{e(m["maker"])}</small>{comp_note}</td>'
            f'<td class="best">{fidx(ix["core_acc"])}</td>'
            f'<td>{fidx(ix["core_prob_skill"])}</td>'
            f'<td>{fidx(ix["core_acc_at_80cov"])}%</td>'
            f'<td>{fidx(ix["agentic_acc"])}</td>'
            f'<td>{fidx(ix["arabic_acc"])}</td>'
            f'<td>{fpct(100 * ece) if ece is not None else "–"}</td>'
            f'<td>{fpct(100 * opt_flip) if opt_flip is not None else "–"}</td>'
            f'<td>{fpct(100 * b_flip) if b_flip is not None else "–"}</td>'
            f'<td>{fms(c1) if c1 is not None else "–"}</td>'
            f'<td>{fusd(cost) if cost is not None else "–"}</td>'
            f'</tr>'
        )

    v2_rows = "".join(v2_row(k) for k in dec_models)
    if base_models:
        v2_rows += '<tr class="sep"><td colspan="12">Plain chat LLM baselines (JSON mode, same frozen cases &amp; ZDR)</td></tr>'
        v2_rows += "".join(v2_row(k) for k in base_models)

    # 14-model v1 Public vs v2.0 Private rank-shift table
    shared = [k for k in dec_models if V2_META.get(k, {}).get("v1") and V2_META[k]["v1"] in R and index(V2_META[k]["v1"]) is not None]
    v1_order = sorted(shared, key=lambda k: index(V2_META[k]["v1"]), reverse=True)
    v2_order = sorted(shared, key=lambda k: V2[k]["indexes"]["core_acc"], reverse=True)
    shift_rows = []
    for k in v2_order:
        m = V2_META[k]
        v1k = m["v1"]
        r1 = v1_order.index(k) + 1
        r2 = v2_order.index(k) + 1
        delta = r1 - r2
        s1 = index(v1k)
        s2 = V2[k]["indexes"]["core_acc"]
        comp = (V2[k].get("all") or {}).get("completion_rate", 1.0)
        b_flip = (V2[k].get("suite:batch_drift") or {}).get("batch_flip_rate", 0.0)
        if delta > 0:
            s_html = f'<span class="shift-up">+{delta}</span>'
        elif delta < 0:
            s_html = f'<span class="shift-dn">{delta}</span>'
        else:
            s_html = '<span class="shift-eq">0</span>'
        if k in ("mammoth1", "elephant1"):
            note = "HTTP 422 on 58/80 multiturn_state cases (role:'tool'); 96.2 / 93.5 Arabic"
        elif k == "gemini_decision1":
            note = "17 HTTP 400 rejections (64-char key limit); 0.0% conjunction violations"
        elif k == "pplx_v12":
            note = "Strong Agentic (93.9) &amp; Contrast (96.7%); 8.3% batch-packing drift"
        elif k == "span02":
            note = "Multilingual #1 (94.5), 0.0% batch flip; high negation asymmetry (0.141)"
        elif k == "jev_114":
            note = "Lowest ECE on board (0.9%) and 0.0% option-order flip"
        elif k == "d1_ultra":
            note = "Highest Core (94.0), Prob Skill (84.6), Agentic (94.3); 0.0% batch flip"
        elif k == "msft_d1":
            note = "0.0% option-order flip and 0.0% batch-packing drift"
        elif k == "drex_max":
            note = "Highest paired contrast accuracy (98.3%); steady #3"
        elif k == "glide":
            note = "Second on Core (93.6) and Prob Skill (84.1); steady #2"
        elif k == "pplx_flash_v12":
            note = "Fastest (301 ms) and cheapest ($0.006/1k) model on the board"
        else:
            note = f"Completion {100 * comp:.1f}%, batch flip {100 * b_flip:.1f}%"
        v1_link = f'/models/{slugs[v1k]}/' if v1k in slugs else "/"
        shift_rows.append(
            f'<tr>'
            f'<td class="m">{logo_maker(m["maker"])}<a href="{v1_link}"><b>{e(m["label"])}</b></a> <small>{e(m["maker"])}</small></td>'
            f'<td>#{r1} <small>({fidx(s1)})</small></td>'
            f'<td>#{r2} <small>({fidx(s2)})</small></td>'
            f'<td>{s_html}</td>'
            f'<td class="m"><small>{note}</small></td>'
            f'</tr>'
        )

    top_k = dec_models[0]
    top_label = V2_META[top_k]["label"]
    top_core = fidx(V2[top_k]["indexes"]["core_acc"])
    top_rk = f"{sig_models[top_k]['rank_min']}–{sig_models[top_k]['rank_max']}" if top_k in sig_models else "1–8"
    v1_ties = sum(1 for b in BENCHES if bench_standing(b)[1])

    article_url = f"{SITE}/blog/v2-private/"
    li_share = f"https://www.linkedin.com/sharing/share-offsite/?url={article_url}"
    article_title = "System One Bench v2.0: Moving to a Sealed Private Vault"
    article_desc = (
        f"Why we replaced public Hugging Face splits with {n_cases:,} sealed private cases ({n_questions:,} decisions) "
        f"under zero data retention, full results for 18 models, and what changed from v1 to v2."
    )

    article_body = f"""{BLOG_CSS}
<article>
<div class="post-head">
  <p class="eyebrow"><a href="/blog/">Blog</a> / Release</p>
  <h1>{e(article_title)}</h1>
  <p class="lede">{e(article_desc)}</p>
  <div class="post-meta">
    <span>4 December 2026</span>
    <span>7 min read</span>
    <span>Eval vault <code>sha256:{e(eval_sha)}</code></span>
    <span>ZDR enforced</span>
  </div>
  <div class="share-row">
    <a class="share-btn pri" href="/">Open live v2.0 leaderboard</a>
    <button class="share-btn" type="button" id="copy-link">Copy article link</button>
    <a class="share-btn" href="{li_share}" target="_blank" rel="noopener">Share on LinkedIn</a>
  </div>
</div>

<div class="tiles">
  {tile("Sealed evaluation set", f"{n_cases:,} cases", f"{n_questions:,} decisions across 17 suites")}
  {tile("Models evaluated", str(len(ordered)), f"{len(dec_models)} System One + {len(base_models)} chat JSON baselines")}
  {tile("Top Core Index", top_core, f"{e(top_label)}, bootstrap rank {top_rk}")}
  {tile("Public vault hashes", f"<code>{e(eval_sha)}</code>", f"Plus {n_canary} canary cases (<code>{e(canary_sha)}</code>)")}
</div>

<figure class="blog-media">
  <video src="/media/system-one-v2.mp4" poster="/media/system-one-v2-poster.png" controls muted playsinline preload="metadata" aria-label="System One Bench v2.0 Private launch reel"></video>
  <figcaption>16-second overview: why v1 saturated, how the sealed ZDR vault works, calibration vs. chat baselines, and the v2.0 tracks.</figcaption>
</figure>

<div class="prose">
  <h2>1. Why v1 broke</h2>
  <p>System One Bench v1 measured 39 decision models on 22 public datasets from Hugging Face. That worked for launch, when nobody had a common ruler for fast classification and routing APIs. Six months later, public splits stopped separating models cleanly:</p>
  <ul>
    <li><b>Statistical ties everywhere:</b> {v1_ties} of {len(BENCHES)} v1 benchmarks ended in a statistical tie for first place. On the v1 Text Index, the top 10 models sat within 2.4 points of each other.</li>
    <li><b>Visible contamination signals:</b> Our median-polish outlier check flagged {len(FLAGS)} model-dataset cells where a model scored at least 10 points and 3.5 standard deviations above what its other scores predicted.</li>
    <li><b>Scoring bugs we wanted to fix openly:</b> Auditing v1 uncovered three real bugs in <code>score.py</code>: failed API calls fell back to <code>argmax = 0</code> (giving accidental credit when option 0 was gold), <code>all.macro_f1</code> pooled heterogeneous label spaces across suites, and <code>ece()</code> dropped predictions with <code>conf == 0.0</code>.</li>
  </ul>
  <p>We archived v1 in full at <a href="/benchmarks/">/benchmarks/</a> and promoted <b>System One Bench v2.0 Private</b> to the main leaderboard. Every v1 scoring bug is fixed in the open <a href="https://github.com/alilibx/system-one-bench/blob/main/v2/scorer.py"><code>v2/scorer.py</code></a> engine.</p>

  <h2>2. Open spec, private vault</h2>
  <p>Keeping test cases secret only works if everything around them is inspectable. v2.0 splits the benchmark down a hard line:</p>
  <ul>
    <li><b>Public in <code>alilibx/system-one-bench</code>:</b> The full suite specification, exact scoring and bootstrap code, runner with Zero Data Retention enforcement, 19 public dev samples, per-suite aggregate scores, and the pre-run SHA-256 lockfile (<a href="/data.lock.json"><code>data.lock.json</code></a>).</li>
    <li><b>Sealed in a private vault:</b> The {n_cases:,} <code>eval</code> cases ({n_questions:,} decisions), a {n_canary}-case quarterly <code>canary</code> holdout (<code>sha256:{e(canary_sha)}</code>) for drift detection, and raw per-case predictions.</li>
    <li><b>Multi-family blind verification:</b> Every private case was drafted under ZDR across distinct model families and cross-verified blindly by a different family before admission (78.1% pre-filter consensus; disagreements were discarded rather than patched).</li>
    <li><b>Hard ZDR in code:</b> <a href="https://github.com/alilibx/system-one-bench/blob/main/v2/runner.py"><code>v2/runner.py</code></a> rejects <code>:free</code> routes outright and injects <code>provider.data_collection = "deny"</code> on every OpenRouter request.</li>
  </ul>
</div>

<div class="wide-block">
  <div class="card">
    <table>
      <tr><th class="m">Dimension</th><th class="m">v1 Public (Archived)</th><th class="m">v2.0 Private (Live Default)</th></tr>
      <tr><td class="m"><b>Test data</b></td><td class="m">22 public Hugging Face splits</td><td class="m">17 sealed private suites ({n_cases:,} cases, {n_questions:,} decisions) + {n_canary} canary</td></tr>
      <tr><td class="m"><b>Contamination control</b></td><td class="m">Post-hoc outlier flags ({len(FLAGS)} flagged)</td><td class="m">Private vault, pre-run SHA-256 lock, ZDR enforced on every call</td></tr>
      <tr><td class="m"><b>Primary metrics</b></td><td class="m">Accuracy, Macro-F1, ECE</td><td class="m">Core Acc, Probabilistic Skill (NLL/Brier), Acc @ 80% coverage, AURC, RPS</td></tr>
      <tr><td class="m"><b>New failure probes</b></td><td class="m">None</td><td class="m">Option-order flips, minimal-edit counterfactuals, probability laws, 16-Q batch drift</td></tr>
      <tr><td class="m"><b>Agentic &amp; Arabic coverage</b></td><td class="m">Generic NLI / sentiment + MSA Arabic</td><td class="m">MCP tool gates, trace judging, cascade routing, PR diffs, 5 Arabic dialects + Arabizi</td></tr>
      <tr><td class="m"><b>Rankings &amp; failures</b></td><td class="m">Point ranks; failed calls fell back to option 0</td><td class="m">5,000-resample cluster-paired bootstrap rank ranges; failed calls strictly wrong</td></tr>
    </table>
  </div>
  <p class="wide-cap">Structural comparison between v1 Public and v2.0 Private.</p>
</div>

<div class="prose">
  <h2>3. Full v2.0 Private results</h2>
  <p>We ran 16 dedicated System One decision models and 2 plain chat LLM baselines in strict JSON mode (<code>GPT-4o mini</code> and <code>GPT-4.1 mini</code>) on the exact same frozen {n_cases:,} cases. Notice the <b>Rank CI</b> column: the top eight decision models sit inside a tight statistical band on Core Accuracy (<code>91.8</code> to <code>94.0</code>), so the differentiators that actually matter in production are <b>Probabilistic Skill</b>, <b>Acc @ 80% coverage</b> (System 1 → System 2 escalation), <b>robustness</b>, <b>latency</b>, and <b>cost</b>.</p>
</div>

<div class="wide-block">
  <div class="card">
    <table>
      <tr>
        <th>Rank CI</th><th class="m">Model</th><th>Core</th><th>Prob Skill</th><th>Acc@80%</th><th>Agentic</th><th>Arabic</th><th>ECE</th><th>Opt Flip</th><th>Batch Flip</th><th>p50 (c=1)</th><th>$/1k</th>
      </tr>
      {v2_rows}
    </table>
  </div>
  <p class="wide-cap">All 18 models evaluated on sealed split <code>eval</code> (<code>sha256:{e(eval_sha)}</code>). Rank CI is the 95% cluster-paired bootstrap rank range across 5,000 resamples. Latency is sequential single-stream median (c=1, n=40). Failed API calls count as wrong.</p>
</div>

<div class="prose">
  <h2>4. v1 Public vs. v2.0 Private: who moved and why</h2>
  <p>Fourteen decision models ran on both v1 Public and v2.0 Private. Comparing their relative rank within that shared 14-model cohort shows that removing public splits and adding agentic, multi-turn, and robustness checks reshuffles the board meaningfully:</p>
</div>

<div class="wide-block">
  <div class="card">
    <table>
      <tr><th class="m">Model (14 shared)</th><th>v1 Public rank</th><th>v2.0 Private rank</th><th>Shift</th><th class="m">What drove the move</th></tr>
      {''.join(shift_rows)}
    </table>
  </div>
  <p class="wide-cap">Relative ranks within the 14 decision models evaluated on both v1 Public and v2.0 Private. <code>d1.2-ultra</code> and <code>d1.3-ultra</code> are new in v2.0.</p>
</div>

<div class="prose">
  <ul>
    <li><b>Biggest climbers:</b> <code>Span-02</code> (+5), <code>Gemini Decision 1</code> (+4), <code>Jev 1.14</code> (+4), <code>d1-ultra</code> (+3), <code>Microsoft-Decision-1</code> (+3), and <code>Drex v2.0</code> (+3). Models that previously trailed on public Hugging Face splits jumped when every prompt was unseen and dialectal Arabic, tool routing, and multi-turn state tracking counted equally.</li>
    <li><b>Why <code>Decider V1.2</code> moved from #1 to #7 (shared):</b> It remains strong on Agentic Control (93.9) and minimal-edit counterfactuals (96.7%) with 0.0% conjunction violations, but showed 8.3% batch-packing drift and lower calibration skill (77.0) than the top group.</li>
    <li><b>Why <code>Mammoth 1</code> and <code>Elephant 1</code> dropped 8 spots:</b> Both actually excelled on Arabic (96.2 and 93.5) and Agentic Control (92.6 and 92.2). Their Core drop is almost entirely due to Baseten’s OpenRouter endpoint returning <code>HTTP 422</code> on 58 of 80 <code>multiturn_state</code> cases containing <code>role: "tool"</code> messages (96.4% overall completion). Similarly, <code>Gemini Decision 1</code> lost 17 cases (97.2% completion) to a 64-character question-key limit (<code>HTTP 400</code>). Under v2’s rule, schema rejections are penalized honestly instead of silently skipped.</li>
  </ul>

  <h2>5. Decision models vs. “just prompt a chat LLM for JSON”</h2>
  <p>The most common question we hear from engineering teams is whether dedicated System One models beat a cheap chat model forced into JSON mode. On identical frozen cases under ZDR, the gap is not close:</p>
  <ul>
    <li><b>Accuracy (+16 to +29 pts):</b> The top six decision models score <code>93.0–94.0</code> Core vs. <code>77.4</code> for <code>GPT-4o mini</code> and <code>64.5</code> for <code>GPT-4.1 mini</code> (whose completion rate fell to 79.7% because of malformed JSON outputs on multi-question schemas).</li>
    <li><b>Calibration (+85 to +93 Prob Skill):</b> Top decision models reach <code>81.0–84.6</code> Probabilistic Skill (and <code>0.9%–3.7%</code> ECE). <code>GPT-4o mini</code> scored <b>&minus;8.1</b>—worse than uniform guessing on NLL/Brier because its self-reported probabilities are severely overconfident.</li>
    <li><b>Latency &amp; cost (6&times;–8&times; faster, 15&times;–70&times; cheaper):</b> Sequential median latency is <code>301–498 ms</code> across the fast decision models vs. <code>2,154–2,337 ms</code> for the chat baselines, at <code>$0.006–$0.037</code> per 1,000 calls vs. <code>$0.184–$0.439</code>.</li>
  </ul>

  <h2>6. Failure modes v1 never saw</h2>
  <p>Track B introduces four behavioral stress tests that run the same underlying decision under controlled perturbations. They exposed sharp architectural differences even among models tied on Core Accuracy:</p>
  <ul>
    <li><b>Batch-question drift (1Q vs. 16Q):</b> Packing an identical question alongside 15 unrelated questions flipped <b>8.3%</b> of <code>Decider V1.2</code> answers, <b>6.7%</b> of <code>Gemini Decision 1</code> answers, and <b>30.0%–31.7%</b> of chat baseline answers—while <code>d1-ultra</code>, <code>Microsoft-Decision-1</code>, <code>Span-02</code>, <code>Drex v2.0</code>, <code>Mammoth 1</code>, and <code>Elephant 1</code> recorded <b>0.0% drift</b>.</li>
    <li><b>Conjunction law violations (<code>P(A&and;B) &le; min(P(A), P(B))</code>):</b> <code>Gemini Decision 1</code> and <code>Decider V1.2</code> had <b>0.0%</b> violations, whereas <code>GPT-6 Luna Decisions</code> violated the probability bound <b>17.2%</b> of the time and <code>Microsoft-Decision-1</code> / <code>Decider Flash V1.2</code> violated it <b>13.8%</b> of the time.</li>
    <li><b>Option-order flips:</b> Shuffling choice labels flipped <b>0.0%</b> of answers on <code>Microsoft-Decision-1</code> and <code>Jev 1.14</code>, and <b>1.0%</b> on <code>Gemini Decision 1</code>, compared to <b>13.0%</b> on <code>GPT-6 Luna Decisions</code> and <b>19.0%</b> on both chat baselines.</li>
    <li><b>Selective System 1 &rarr; System 2 escalation:</b> When routing the 20% lowest-confidence decisions to a slow reasoner (<code>Acc @ 80% coverage</code>), <code>d1.2-ultra</code> reaches <b>97.7%</b> and <code>d1-ultra</code> / <code>GLiDE</code> reach <b>97.6%</b>—confirming that native decision probabilities actually know when to escalate.</li>
    <li><b>Minimal-edit counterfactuals:</b> <code>Drex Max</code> achieved <b>98.3%</b> paired contrast accuracy (getting both sides of a single-clause flip right), followed by <code>d1.2-ultra</code> and <code>Decider V1.2</code> at <b>96.7%</b>.</li>
  </ul>

  <h2>7. What comes next (v2.1) &amp; how to verify</h2>
  <p>Everything needed to audit our methodology or test your own model against the public dev split is live in the repository:</p>
  <pre>git clone https://github.com/alilibx/system-one-bench
python3 -m v2.vault validate --vault v2/dev_samples --split dev
python3 -m unittest v2/tests/test_v2.py -v</pre>
  <p>Next up for <b>v2.1</b>: sealed Private Vision suites (UI state verification, messy receipts and forms, multi-image before/after diffs, and bounding-box grounding) plus our optional Omnimodal track (audio triage, multi-page PDF policy audits, and short-clip video checks). If you build a System One decision model and want an official ZDR run on the private vault, open an issue on <a href="https://github.com/alilibx/system-one-bench">GitHub</a>.</p>
</div>
</article>
<script>
(function(){{
  var b = document.getElementById("copy-link");
  if (!b) return;
  b.addEventListener("click", function(){{
    var url = "{article_url}";
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(url).then(function(){{
        b.textContent = "Copied link";
        setTimeout(function(){{ b.textContent = "Copy article link"; }}, 2000);
      }});
    }}
  }});
}})();
</script>
"""
    u_article = page("blog/v2-private", f"{article_title}: System One Bench", article_desc, article_body)

    index_desc = "Dispatches, release notes, and empirical analysis from System One Bench."
    index_body = f"""{BLOG_CSS}
<p class="eyebrow">System One Bench</p>
<h1>Blog</h1>
<p class="lede">Release notes, methodology deep dives, and empirical findings from our evaluations of decision models.</p>
<div class="post-list">
  <a class="post-item" href="/blog/v2-private/">
    <div class="post-date">4 Dec 2026<br>7 min read</div>
    <div>
      <div class="post-title">{e(article_title)}</div>
      <p class="post-summary">{e(article_desc)}</p>
      <div class="post-tags">Release &middot; 18 models &middot; 1,315 sealed cases &middot; v1 vs v2</div>
    </div>
  </a>
</div>
"""
    u_index = page("blog", "Blog: System One Bench", index_desc, index_body)
    return [u_index, u_article]


urls = [SITE + "/"]
urls += blog_pages()
urls += [model_page(k) for k in runs]
urls += [compare_page(a, b) for i, a in enumerate(text_rank) for b in text_rank[i + 1:]]
urls += [hub_page()] + [bench_page(b) for b in BENCHES]
(OUT / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                 + "".join(f"  <url><loc>{u}</loc></url>\n" for u in urls) + "</urlset>\n")
# shields.io endpoint badges for the README: https://img.shields.io/endpoint?url=https://systemonebench.dev/badge/<name>.json
badges = {"models": ("models", str(len(runs)))}
if V2:
    v2_dec = sorted([k for k in V2 if not V2_META.get(k, {}).get("baseline")],
                    key=lambda k: (V2[k].get("indexes") or {}).get("core_acc") or -1, reverse=True)
    if v2_dec:
        badges["v2-leader"] = ("v2.0 private leader", f"{V2_META[v2_dec[0]]['label']} · {fidx(V2[v2_dec[0]]['indexes']['core_acc'])}")
if text_rank:
    badges["text-leader"] = ("text leader", f"{MODELS[text_rank[0]]['label']} · {fidx(index(text_rank[0]))}")
if vision_rank:
    badges["vision-leader"] = ("vision leader", f"{MODELS[vision_rank[0]]['label']} · {fidx(vindex(vision_rank[0]))}")
for b in BENCHES:  # badge/bench-<benchmark>.json: that benchmark's leader, or "tie" when the lead is within noise
    ks, tied, get, _ = bench_standing(b)
    if ks:
        badges[f"bench-{b['slug']}"] = (f"{b['meta']['label']} leader",
                                        f"{MODELS[ks[0]]['label']} · {100 * get(ks[0]):.1f}" + (f" (tied with {len(tied)})" if tied else ""))
(OUT / "badge").mkdir(exist_ok=True)
for name, (label, message) in badges.items():
    (OUT / "badge" / f"{name}.json").write_text(json.dumps({"schemaVersion": 1, "label": label, "message": message, "color": "2a78d6"}) + "\n")
(OUT / "pages.json").write_text(json.dumps({k: f"/models/{slugs[k]}/" for k in runs}, indent=1) + "\n")
flags = {}
for (k, s), expected in FLAGS.items():
    flags.setdefault(k, {})[s] = round(expected, 4)
(OUT / "flags.json").write_text(json.dumps(flags, indent=1) + "\n")  # read by the main page's leaderboard
(OUT / "benchmarks.json").write_text(json.dumps({b["key"]: f"/benchmarks/{b['slug']}/" for b in BENCHES}, indent=1) + "\n")
n_compare = len(text_rank) * (len(text_rank) - 1) // 2
print(f"{len(runs)} model pages, {n_compare} comparison pages, {len(BENCHES)} benchmark pages and a hub, sitemap with {len(urls)} URLs")
