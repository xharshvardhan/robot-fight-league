"""Generate a plain, offline local HTML index (runs/planner/videos.html) of all planner fight clips.

Pairs every MP4 in runs/planner/ with its 10 fps Video Coach JSON (*.coach.json), filmed bout
telemetry (*.film), and held-out panel TSV (panel_*.tsv) where available. Zero external dependencies,
never published anywhere — purely for local owner review.
"""
import argparse
import csv
import glob
import html
import json
import os
import re
from datetime import datetime


COACH_KEYS = ("balance", "distance", "punch_quality", "defence", "footwork", "looks_like_boxing")


def parse_film_log(path: str) -> dict:
    out = {}
    if not os.path.exists(path):
        return out
    try:
        with open(path, errors="ignore") as f:
            for line in f:
                s = line.strip()
                if s.startswith("{") and '"bouts"' in s:
                    out["bout"] = json.loads(s)
                elif s.startswith("steadiness:"):
                    out["steady"] = json.loads(s.split("steadiness:", 1)[1].strip())
                elif s.startswith("SHOWCASE_SUMMARY:"):
                    out["showcase"] = json.loads(s.split("SHOWCASE_SUMMARY:", 1)[1].strip())
    except Exception:
        pass
    return out


def load_panels(planner_dir: str) -> dict:
    """Map fighter name -> list of held-out panel row dicts from panel_*.tsv."""
    panels = {}
    for p in sorted(glob.glob(os.path.join(planner_dir, "panel_*.tsv"))):
        try:
            with open(p, errors="ignore") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            for r in rows:
                fn = (r.get("fighter") or "").strip()
                if not fn:
                    continue
                panels.setdefault(fn, []).append(r)
        except Exception:
            pass
    return panels


def match_panel_rows(stem: str, film_meta: dict, panels: dict):
    cand = []
    if "bout" in film_meta and film_meta["bout"].get("fighter"):
        cand.append(film_meta["bout"]["fighter"])
    if "showcase" in film_meta and film_meta["showcase"].get("fighter"):
        cand.append(film_meta["showcase"]["fighter"])
    # Extract sp_vXX / pilot_vXX token from filename
    m = re.search(r"((?:sp|pilot|zrl|rfx|ik)_[a-z0-9_]+?)(?:_vs_|_best|_self|_s\d|$)", stem)
    if m:
        cand.append(m.group(1))
    m2 = re.search(r"show_(v\d+[a-z0-9_]*?)_vs_", stem)
    if m2:
        cand.append("sp_" + m2.group(1))
    for k in cand:
        if k in panels:
            return k, panels[k]
        # Prefix fallback
        for pk, rows in panels.items():
            if pk.startswith(k) or k.startswith(pk):
                return pk, rows
    return "", []


def summarize_panel(rows: list) -> dict:
    if not rows:
        return {}
    by_opp = {}
    for r in rows:
        opp = (r.get("opponent") or "").strip()
        if opp:
            by_opp[opp] = r
    nets = []
    max_jerk = max_flat = max_down = 0.0
    for opp in ("brawler", "best", "circle", "clips", "self"):
        if opp in by_opp:
            nets.append(f"{opp[:4]}:{by_opp[opp].get('net', '?')}")
    for opp, r in by_opp.items():
        if opp not in ("brawler", "best", "circle", "clips", "self"):
            nets.append(f"{opp[:8]}:{r.get('net', '?')}")
        for k, acc in (("jerk", "j"), ("flat_feet", "f"), ("white_down", "d")):
            try:
                v = float(r.get(k, 0) or 0)
                if acc == "j":
                    max_jerk = max(max_jerk, v)
                elif acc == "f":
                    max_flat = max(max_flat, v)
                else:
                    max_down = max(max_down, v)
            except ValueError:
                pass
    return {
        "n_rows": len(by_opp),
        "nets": " | ".join(nets[:6]),
        "max_jerk": round(max_jerk, 1),
        "max_flat": round(max_flat, 3),
        "max_down": round(max_down, 3),
        "kill_jerk": max_jerk > 35.0,
        "kill_flat": max_flat > 0.85,
    }


def load_coach(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        d = json.load(open(path))
        sc = d.get("scores", {})
        vals = [int(sc.get(k, 0)) for k in COACH_KEYS]
        bouts = d.get("bouts", [])
        w = sum(1 for b in bouts if str(b.get("better", "")).upper().startswith("WHITE"))
        bl = sum(1 for b in bouts if str(b.get("better", "")).upper().startswith("BLUE"))
        dr = max(0, len(bouts) - w - bl)
        cw = sum(int(b.get("clean_punches_white", 0) or 0) for b in bouts)
        cb = sum(int(b.get("clean_punches_blue", 0) or 0) for b in bouts)
        faults = d.get("faults", [])
        top_fault = faults[0].get("fault", "") if faults else ""
        return {
            "total": sum(vals),
            "sub": "/".join(map(str, vals)),
            "vals": vals,
            "bouts_str": f"{w}-{bl}-{dr}",
            "clean_str": f"{cw}v{cb}",
            "keep": str(d.get("keep", ""))[:180],
            "top_fault": str(top_fault)[:160],
        }
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/planner")
    ap.add_argument("--out", default="runs/planner/videos.html")
    a = ap.parse_args()

    panels = load_panels(a.dir)
    mp4s = sorted(glob.glob(os.path.join(a.dir, "*.mp4")), key=lambda p: os.path.getmtime(p), reverse=True)
    items = []
    for mp4 in mp4s:
        fname = os.path.basename(mp4)
        stem = fname[:-4]
        sz_mb = os.path.getsize(mp4) / (1024 * 1024)
        mtime = datetime.fromtimestamp(os.path.getmtime(mp4)).strftime("%d %b %H:%M")
        coach = load_coach(os.path.join(a.dir, stem + ".coach.json"))
        fmeta = parse_film_log(os.path.join(a.dir, stem + ".film"))
        pkey, prows = match_panel_rows(stem, fmeta, panels)
        psum = summarize_panel(prows)
        is_leader = stem in ("show_v15b_vs_v12b", "show_v15b_vs_v12b_s1", "show_v17a_vs_v15b")
        is_showcase = stem.startswith("showcase_")
        items.append({
            "fname": fname, "stem": stem, "sz_mb": round(sz_mb, 1), "mtime": mtime,
            "mtime_ts": os.path.getmtime(mp4),
            "coach": coach, "fmeta": fmeta, "pkey": pkey, "psum": psum,
            "is_leader": is_leader, "is_showcase": is_showcase,
        })

    n_coached = sum(1 for x in items if x["coach"])
    now_str = datetime.now().strftime("%d %b %Y, %H:%M IST")

    featured = [x for x in items if x["is_showcase"] or x["is_leader"]]
    # Order featured: showcase first, then v15b s0, v15b s1, v17a
    featured.sort(key=lambda x: (0 if x["is_showcase"] else 1, x["stem"]))

    def render_card(x: dict) -> str:
        c = x["coach"]
        p = x["psum"]
        fm = x["fmeta"]
        badges = []
        if x["is_showcase"]:
            badges.append('<span class="badge showcase">PRESENTATION SHOWCASE</span>')
        if x["is_leader"]:
            badges.append('<span class="badge leader">CURRENT LEADER</span>')
        if c:
            cls = "good" if c["total"] >= 32 else ("mid" if c["total"] >= 28 else "bad")
            badges.append(f'<span class="badge {cls}">Coach {c["total"]}/60 ({c["sub"]})</span>')
        if p:
            if p["kill_jerk"]:
                badges.append(f'<span class="badge bad">JERK {p["max_jerk"]}&gt;35</span>')
            if p["kill_flat"]:
                badges.append(f'<span class="badge warn">FLAT {p["max_flat"]}&gt;0.85</span>')
        bout_line = ""
        if "bout" in fm:
            b = fm["bout"]
            st = fm.get("steady", {})
            bout_line = (f"Filmed 8 bouts: net <b>{b.get('white_net_Ns','?')}</b> "
                         f"({b.get('white_landed_Ns','?')}/{b.get('blue_landed_Ns','?')}), "
                         f"left {b.get('white_left_arm_share','?')}, "
                         f"jerk {round(st.get('joint_jerk_rad_s2',0),1)}, "
                         f"flat {round(st.get('both_feet_planted',0),3)}, "
                         f"down {b.get('white_ever_down','?')}")
        elif "showcase" in fm:
            b = fm["showcase"]
            st = b.get("steadiness", {})
            bout_line = (f"Presentation-only (h2_v1 frozen): net <b>{b.get('white_net_Ns','?')}</b> "
                         f"({b.get('white_landed_Ns','?')}/{b.get('blue_landed_Ns','?')}), "
                         f"3 cams + square ring + gloves + real HUD, "
                         f"jerk {round(st.get('joint_jerk_rad_s2',0),1)}, flat {round(st.get('both_feet_planted',0),3)}")
        panel_line = f"Panel ({html.escape(x['pkey'])}): <code>{html.escape(p['nets'])}</code>" if p else ""
        coach_note = ""
        if c:
            coach_note = (f"<div class='note'><b>Coach ({c['bouts_str']}, {c['clean_str']} clean):</b> "
                          f"{html.escape(c['top_fault'] or c['keep'])}</div>")
        return f"""
        <article class="card" data-name="{html.escape(x['stem'].lower())}" data-coach="{c.get('total', -1)}" data-ts="{int(x['mtime_ts'])}">
          <video controls preload="none" src="{html.escape(x['fname'])}"></video>
          <div class="body">
            <div class="badges">{' '.join(badges)}</div>
            <h3>{html.escape(x['stem'])}</h3>
            <div class="meta">{x['mtime']} &middot; {x['sz_mb']} MB</div>
            {f'<div class="stat">{bout_line}</div>' if bout_line else ''}
            {f'<div class="stat">{panel_line}</div>' if panel_line else ''}
            {coach_note}
          </div>
        </article>"""

    cards_feat = "\n".join(render_card(x) for x in featured)
    cards_all = "\n".join(render_card(x) for x in items)

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Robot Fight League — Local Clip Index (runs/planner)</title>
<style>
:root{{--bg:#f6f4ef;--card:#fff;--fg:#1c1b19;--mut:#646058;--line:#ddd8ce;--good:#1f7a4c;--mid:#a36a00;--bad:#b92b27;--blue:#2457b8}}
@media(prefers-color-scheme:dark){{:root{{--bg:#151412;--card:#1f1e1b;--fg:#ece9e2;--mut:#a39d92;--line:#33302b;--good:#46b87c;--mid:#e0a440;--bad:#ef6a5f;--blue:#7ea4f2;color-scheme:dark}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,"Segoe UI",sans-serif}}
main{{max-width:1360px;margin:auto;padding:24px 20px 64px}}
h1{{margin:0 0 6px;font-size:26px}}h2{{margin:32px 0 10px;padding-top:16px;border-top:2px solid var(--line);font-size:19px}}
.lede{{color:var(--mut);max-width:86ch;margin:0 0 14px}}
.controls{{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}}
input,select{{padding:7px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);font:inherit}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:16px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}}
video{{width:100%;aspect-ratio:16/9;background:#000;display:block}}
.body{{padding:11px 13px 13px}}
h3{{margin:6px 0 2px;font-size:15px;word-break:break-word}}
.meta{{font-size:12px;color:var(--mut);margin-bottom:6px}}
.stat{{font-size:12.5px;margin:3px 0}}
.note{{font-size:12px;color:var(--mut);border-left:3px solid var(--mid);padding-left:8px;margin-top:7px}}
.badges{{display:flex;gap:6px;flex-wrap:wrap}}
.badge{{font-size:11px;font-weight:700;padding:2px 7px;border-radius:999px;background:var(--line);color:var(--fg)}}
.badge.good{{background:var(--good);color:#fff}}.badge.mid{{background:var(--mid);color:#fff}}.badge.bad{{background:var(--bad);color:#fff}}
.badge.warn{{background:#7a4b00;color:#fff}}.badge.leader{{background:var(--blue);color:#fff}}.badge.showcase{{background:#6a2ca0;color:#fff}}
code{{font:11.5px ui-monospace,Menlo,monospace}}
</style></head><body><main>
<h1>Robot Fight League — Local Fight Index</h1>
<p class="lede">Plain offline local index of <b>{len(items)}</b> films in <code>runs/planner/</code> ({n_coached} scored by 10 fps Video Coach). Generated {now_str}. Current leader: 3-seed, 2-film <b>sp_v15b_jerk28w2</b> / <b>sp_v17a_evade</b> (Coach 32–33/60, untouched <code>h2_v1</code>, 0% falls). Scores follow <code>bal/dist/punch/def/foot/looks</code>; kill lines <code>jerk &gt; 35</code>, <code>flat_feet &gt; 0.85</code>.</p>

<h2>Leader &amp; Presentation Showcase</h2>
<div class="grid">{cards_feat}</div>

<h2>All Planner Films ({len(items)})</h2>
<div class="controls">
  <input id="q" type="search" placeholder="Filter by fighter or clip name..." oninput="filterCards()">
  <select id="sort" onchange="sortCards()">
    <option value="new">Sort: Newest first</option>
    <option value="coach">Sort: Highest Coach score</option>
    <option value="name">Sort: Name (A-Z)</option>
  </select>
</div>
<div id="all" class="grid">{cards_all}</div>
</main>
<script>
function filterCards(){{
  const q=document.getElementById('q').value.trim().toLowerCase();
  document.querySelectorAll('#all .card').forEach(c=>{{
    c.style.display=(!q||c.dataset.name.includes(q))?'':'none';
  }});
}}
function sortCards(){{
  const mode=document.getElementById('sort').value, g=document.getElementById('all');
  const arr=[...g.children];
  arr.sort((a,b)=>mode==='coach'?(+b.dataset.coach-+a.dataset.coach):mode==='name'?a.dataset.name.localeCompare(b.dataset.name):(+b.dataset.ts-+a.dataset.ts));
  arr.forEach(x=>g.appendChild(x));
}}
</script></body></html>"""

    with open(a.out, "w") as f:
        f.write(doc)
    print(f"WROTE_VIDEOS_HTML: {a.out} ({len(items)} films, {n_coached} coached, {os.path.getsize(a.out)//1024} KB)")


if __name__ == "__main__":
    main()
