"""Build the Pokémon matchup matrix page from the human-team round robin (scripts/rank_human_teams.py).

    uv run --no-project --python 3.12 --with choix==0.5.0 --with scipy python scripts/human_matchup_matrix.py \
        --db DB --out matchup_matrix.html

Cell (A, B) covers every battle between a team with A and not B and a team with B and not A, each pair of
teams counted once. It holds two numbers: the win rate of the A teams, and the counter edge, which is that win
rate minus the one the two teams' overall Bradley-Terry strengths predict. A cell is "clear" when its edge is
more than CLEAR_SE standard errors from zero; the standard error comes from redrawing the teams with replacement.
The same numbers go to a JSON file beside the page. The page reads T3 Code's theme colors when they exist.
"""
import argparse
import base64
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from echarts_chart import ECHARTS
from rank_human_teams import human_team_ids, win_matrix

SPRITES = Path(__file__).resolve().parents[2] / "notes/Blog/visuals/search-loop/sprites"
NAMES = {"floetteeternal": "Eternal Floette"}
CLEAR_SE = 3


def cells(value, has, weight):
    """Weighted mean of value[i, j] over teams i with A, not B, and teams j with B, not A (NaN if empty)."""
    k = has.shape[1]
    out = np.full((k, k), np.nan)
    for a in range(k):
        out[a, a] = 0.0
        for b in range(k):
            if a != b:
                row, col = weight * has[:, a] * ~has[:, b], weight * has[:, b] * ~has[:, a]
                denom = row.sum() * col.sum()
                if denom > 0:
                    out[a, b] = row @ value @ col / denom
    return out


def _finite_grid(arr):
    return [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in arr]


def analyse(db, n_species, redraws, seed):
    import choix  # ty: ignore[import-not-found]
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    ids = human_team_ids(con)
    key = dict(con.execute("SELECT team_id, species_key FROM team"))
    teams = [set(key[t].split(",")) for t in ids]
    counts = Counter(s for t in teams for s in t)
    common = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n_species]
    species = [s for s, _ in common]
    has = np.array([[s in t for s in species] for t in teams])
    points, battles = win_matrix(con, ids, (1, 2, 3, 4))
    off = ~np.eye(len(ids), dtype=bool)
    if battles[off].min() < 1:
        raise SystemExit("human_matchup_matrix: some team pairs have no recorded battles")
    np.fill_diagonal(battles, 1)
    win = points / battles
    strength = choix.ilsr_pairwise_dense(points, alpha=1e-3)
    surprise = win - 1 / (1 + np.exp(strength[None] - strength[:, None]))
    np.fill_diagonal(surprise, 0)
    ones = np.ones(len(ids))
    rate, edge = cells(win, has, ones), cells(surprise, has, ones)
    rng = np.random.default_rng(seed)
    draws = np.array([cells(surprise, has, np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float))
                      for _ in range(redraws)])
    valid = np.isfinite(draws).sum(axis=0)
    se = np.full(edge.shape, np.nan)
    ok = valid >= 2
    if ok.any():
        se[ok] = np.nanstd(draws[:, ok], axis=0)
    order = leaves_list(linkage(np.nan_to_num(edge, nan=0.0), "average", optimal_ordering=True))
    pick = np.ix_(order, order)
    return {"species": [species[i] for i in order], "teams_with": [common[i][1] for i in order],
            "teams": len(ids), "battles": int((battles.sum() - len(ids)) / 2),
            "win_rate": _finite_grid(rate[pick]), "edge": _finite_grid(edge[pick]), "se": _finite_grid(se[pick])}


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which Pokémon counter which</title><style>
:root{--ink:var(--foreground,#0b0b0b);--ink2:var(--muted-foreground,#5f5e5a);--line:var(--border,#dddcd6)}
html{font-family:var(--font-sans,-apple-system,"Helvetica Neue",Arial,sans-serif);font-size:14px;line-height:1.45;color:var(--ink)}
html.alone{background:#fcfcfb}html.alone body{max-width:860px;margin:0 auto;padding:24px 16px}
@media(prefers-color-scheme:dark){html.alone{--ink:#f2f1ee;--ink2:#a9a8a2;--line:#3a3a38;background:#161615;color-scheme:dark}}
h2{font-size:18px;line-height:1.3;margin:0 0 4px;text-wrap:balance}p{margin:0;color:var(--ink2);max-width:68ch}
.ask{display:flex;align-items:center;gap:10px;margin:20px 0 10px;font-weight:600}.ask img{width:52px;height:52px;object-fit:contain}
select{font:inherit;color:inherit;background:transparent;border:1px solid var(--line);border-radius:6px;padding:8px 10px;min-height:40px}select option{color:#0b0b0b;background:#fff}
.two{display:grid;grid-template-columns:1fr 1fr;gap:8px 28px}@media(max-width:520px){.two{grid-template-columns:1fr}}
h3{font-size:13px;font-weight:600;margin:0 0 4px}.a{display:grid;grid-template-columns:36px 1fr auto;gap:8px;align-items:center;border-top:1px solid var(--line);padding:3px 0;min-height:40px}
.a img{width:36px;height:36px;object-fit:contain}.a b{font-variant-numeric:tabular-nums}.a span{display:block;font-size:12px;color:var(--ink2)}
.bar{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin:28px 0 6px}
.sw{display:flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}.sw button{font:inherit;color:inherit;background:none;border:0;padding:8px 12px;min-height:40px;cursor:pointer}
.sw button[aria-pressed=true]{background:var(--ink);color:var(--background,#fcfcfb)}@media(prefers-color-scheme:dark){html.alone .sw button[aria-pressed=true]{color:#161615}}
.key{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--ink2)}.key i{width:110px;height:10px;border-radius:2px}
.wrap{overflow-x:auto}#m{min-width:640px;height:720px}.foot{font-size:12px;margin-top:8px}
:focus-visible{outline:2px solid var(--ring,#257de0);outline-offset:2px}
</style></head><body>
<h2>Which Pokémon counter which</h2>
<p id="sub"></p>
<div class="ask"><label for="s">You face</label><img id="si" alt=""><select id="s"></select></div>
<p class="foot" style="margin:0 0 10px">Points are the counter edge: how far the win rate sits above or below what the two sides' overall strength predicts.</p>
<div class="two"><div><h3>Perform better than expected</h3><div id="good"></div></div><div><h3>Perform worse than expected</h3><div id="bad"></div></div></div>
<div class="bar"><div class="sw" role="group" aria-label="What the colors show"><button data-k="edge" aria-pressed="true">Counter edge</button><button data-k="win_rate" aria-pressed="false">Win rate</button></div>
<div class="key"><span id="lo"></span><i id="ramp"></i><span id="hi"></span></div></div>
<p class="foot" id="how"></p><div class="wrap"><div id="m"></div></div>
<p class="foot" id="foot"></p>
<script src="__ECHARTS__"></script><script>
const D=__DATA__,IMG=__SPRITES__,NAME=D.species.map(s=>(__NAMES__)[s]||s[0].toUpperCase()+s.slice(1)),n=NAME.length,$=id=>document.getElementById(id);
const root=document.documentElement,css=v=>getComputedStyle(root).getPropertyValue(v).trim();
if(!css("--foreground"))root.classList.add("alone");
const clear=(r,c)=>D.edge[r][c]!=null&&D.se[r][c]!=null&&Math.abs(D.edge[r][c])>__CLEAR__*D.se[r][c];
const signed=v=>{const x=Math.round(v*100);return(x>0?"+":x<0?"−":"")+Math.abs(x)},pct=v=>Math.round(v*100)+"%";
let kind="edge",face=D.species.indexOf("archaludon"),chart;if(face<0)face=0;
$("sub").textContent=`Each square compares teams that carry one Pokémon with teams that carry the other. The ${n} most common Pokémon on ${D.teams} human-made teams, ${D.battles.toLocaleString("en-US")} Foul Play battles.`;
$("foot").textContent="Numbers appear where the counter edge exceeds __CLEAR__ conditional bootstrap standard errors (holding fitted Bradley-Terry strengths fixed; screened across all pairs). A positive edge does not guarantee a winning matchup — check Win rate. Every square describes whole teams, so part of an edge can come from usual teammates.";
NAME.map((x,i)=>[x,i]).sort((a,b)=>a[0].localeCompare(b[0])).forEach(([x,i])=>$("s").add(new Option(x,i)));
function list(el,rows){el.innerHTML=rows.map(r=>`<div class="a"><img src="${IMG[r]}" alt=""><div>${NAME[r]}<span>Its teams win ${pct(D.win_rate[r][face])} against ${NAME[face]} teams</span></div><b>${signed(D.edge[r][face])} points</b></div>`).join("")||"<p>No clear one</p>"}
function pick(i){face=i;$("s").value=i;$("si").src=IMG[i];const o=[...NAME.keys()].filter(r=>r!==i&&clear(r,i)).sort((a,b)=>D.edge[b][i]-D.edge[a][i]);
 list($("good"),o.filter(r=>D.edge[r][i]>0).slice(0,4));list($("bad"),o.filter(r=>D.edge[r][i]<0).reverse().slice(0,4));draw()}
function draw(){
 const ink=getComputedStyle(root).color,rgb=ink.match(/[\d.]+/g).map(Number),light=/^rgb/.test(ink)?rgb[0]+rgb[1]+rgb[2]>380:rgb[0]>(rgb[0]>1?50:.5);
 const ramp=light?["#eb6263","#383838","#338ced"]:["#ec4647","#efefef","#257de0"],e=kind==="edge",lim=e?.06:.2,mid=e?0:.5;
 $("ramp").style.background=`linear-gradient(90deg,${ramp})`;$("lo").textContent=e?"−6 points":"30%";$("hi").textContent=e?"+6 points":"70%";
 $("how").textContent=e?"Read across a row: blue means teams with that Pokémon win more against the column's Pokémon than overall team strength predicts. The outlined column is the Pokémon you face; select any square to change it.":"Read across a row: blue means teams with that Pokémon win more than half against the column's Pokémon. This mixes counters with plain team strength.";
 const rich=Object.fromEntries(D.species.map((s,i)=>["p"+i,{height:30,width:30,align:"center",backgroundColor:{image:IMG[i]}}]));
 const axis={type:"category",data:NAME.map((_,i)=>String(i)),axisLine:{show:false},axisTick:{show:false},splitArea:{show:false},axisLabel:{interval:0,margin:4,formatter:v=>`{p${v}|}`,rich}};
 const data=[];for(let r=0;r<n;r++)for(let c=0;c<n;c++)if(r!==c)data.push({value:[c,r,D[kind][r][c]],itemStyle:c===face?{borderColor:ink,borderWidth:1.5}:{},label:{show:clear(r,c),formatter:e?signed(D.edge[r][c]):pct(D.win_rate[r][c]).slice(0,-1)}});
 const bg=css("--background")||(light?"#161615":"#fcfcfb");
 chart=chart||echarts.init($("m"),null,{renderer:"svg"});
 chart.setOption({backgroundColor:"transparent",animation:false,aria:{enabled:true,label:{description:"Matchup matrix of the most common Pokémon. The selector above lists the same numbers for one Pokémon at a time."}},
  grid:{left:40,right:4,top:58,bottom:4},xAxis:{...axis,position:"top"},yAxis:{...axis,inverse:true},
  tooltip:{confine:true,backgroundColor:bg,borderColor:css("--line")||"#888",textStyle:{color:ink,fontSize:13},formatter:p=>{const[c,r]=p.value;if(p.seriesType!=="heatmap"||D.win_rate[r][c]==null)return"";const se=D.se[r][c]==null?"n/a":`${(D.se[r][c]*196).toFixed(1)} points (approx. 95% interval)`;return`<b>${NAME[r]}</b> teams against <b>${NAME[c]}</b> teams<br>Win rate ${pct(D.win_rate[r][c])}<br>Counter edge ${(D.edge[r][c]*100).toFixed(1).replace("-","−")} ± ${se}`}},
  visualMap:{show:false,seriesIndex:0,min:mid-lim,max:mid+lim,dimension:2,inRange:{color:ramp}},
  series:[{type:"heatmap",data,itemStyle:{borderColor:bg,borderWidth:2,borderRadius:3},label:{fontSize:11,color:ink,textBorderWidth:0},emphasis:{itemStyle:{borderColor:ink,borderWidth:1.5}}}],
  graphic:[{type:"text",left:40,top:2,silent:true,style:{text:"Opponent has →",fill:css("--ink2"),fontSize:12}}]},true);
}
$("s").onchange=ev=>pick(+ev.target.value);
document.querySelectorAll(".sw button").forEach(b=>b.onclick=()=>{kind=b.dataset.k;document.querySelectorAll(".sw button").forEach(x=>x.setAttribute("aria-pressed",x===b));draw()});
pick(face);chart.on("click",p=>{if(p.seriesType==="heatmap")pick(p.value[0])});
addEventListener("resize",()=>chart.resize());matchMedia("(prefers-color-scheme:dark)").addEventListener("change",draw);
new MutationObserver(draw).observe(root,{attributes:true,attributeFilter:["class","style","data-theme"]});
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--species", type=int, default=20, help="how many of the most common Pokémon to show")
    ap.add_argument("--redraws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261219)
    a = ap.parse_args()
    data = analyse(a.db, a.species, a.redraws, a.seed)
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    sprites = ["data:image/png;base64," + base64.b64encode((SPRITES / f"{s}.png").read_bytes()).decode() for s in data["species"]]
    page = PAGE
    for mark, text in {"__ECHARTS__": ECHARTS, "__DATA__": json.dumps(data, allow_nan=False), "__SPRITES__": json.dumps(sprites),
                       "__NAMES__": json.dumps(NAMES), "__CLEAR__": str(CLEAR_SE)}.items():
        page = page.replace(mark, text)
    out.write_text(page)
    edge = np.array([[np.nan if v is None else v for v in row] for row in data["edge"]], dtype=float)
    se = np.array([[np.nan if v is None else v for v in row] for row in data["se"]], dtype=float)
    finite = np.isfinite(edge) & np.isfinite(se)
    print(json.dumps({"clear_pairs": int((finite & (np.abs(edge) > CLEAR_SE * se)).sum() // 2), "pairs": a.species * (a.species - 1) // 2, "order": data["species"]}))


if __name__ == "__main__":
    main()
