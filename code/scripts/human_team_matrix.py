"""Build the team-against-team matchup matrix page, every team shown as its six Pokémon.

    python scripts/human_team_matrix.py --db DEEP_DB --ranking ranking.json --out team_matrix.html

DEEP_DB is a round robin of a few teams with many battles per pair: `rank_human_teams.py build --team-ids ...`,
then `battle --per-pass 50 --passes 4`. Teams are listed in the order of --ranking, the ranking of all human-made
teams. Each cell is the row team's win rate against the column team. The numbers also go to a JSON file beside the page.
"""
import argparse
import base64
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from echarts_chart import ECHARTS
from rank_human_teams import human_team_ids, win_matrix

SPRITES = Path(__file__).resolve().parents[2] / "notes/Blog/visuals/search-loop/sprites"


def load(db, ranking):
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    ids = human_team_ids(con)
    if len(ids) < 2:
        raise SystemExit(f"team matrix: need at least 2 teams, found {len(ids)}")
    passes = sorted({int(n.split(";")[0].split()[1]) for (n,) in con.execute("SELECT DISTINCT note FROM batch")})
    points, battles = win_matrix(con, ids, passes)
    per_pair = battles[~np.eye(len(ids), dtype=bool)]
    if per_pair.min() < 1 or per_pair.min() != per_pair.max():
        raise SystemExit(f"team matrix: pairs have {per_pair.min():.0f} to {per_pair.max():.0f} battles; finish the round robin")
    info = {r["team_id"]: r for r in json.loads(Path(ranking).read_text())["ranking"]}
    order = sorted(range(len(ids)), key=lambda i: info[ids[i]]["alpha_rank_rank"])
    win = (points / np.where(battles > 0, battles, 1))[np.ix_(order, order)]
    teams = [info[ids[i]] for i in order]
    is_top = [t["alpha_rank_rank"] for t in teams] == list(range(1, len(teams) + 1))
    return {"per_pair": int(per_pair[0]), "ranked_teams": len(info), "is_top_subset": is_top,
            "teams": [{"id": t["sources"][0]["id"], "place": t["alpha_rank_rank"], "species": t["species"].split(",")} for t in teams],
            "win_rate": win.round(4).tolist()}


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which team beats which</title><style>
:root{--ink:var(--foreground,#0b0b0b);--ink2:var(--muted-foreground,#5f5e5a);--line:var(--border,#dddcd6)}
html{font-family:var(--font-sans,-apple-system,"Helvetica Neue",Arial,sans-serif);font-size:14px;line-height:1.45;color:var(--ink)}
html.alone{background:#fcfcfb}html.alone body{max-width:900px;margin:0 auto;padding:24px 16px}
@media(prefers-color-scheme:dark){html.alone{--ink:#f2f1ee;--ink2:#a9a8a2;--line:#3a3a38;background:#161615;color-scheme:dark}}
h2{font-size:18px;line-height:1.3;margin:0 0 4px}p{margin:0;color:var(--ink2);max-width:80ch}
.ask{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;margin:20px 0 14px;font-weight:600}.six{display:flex}.six img{width:44px;height:44px;object-fit:contain}
select{font:inherit;color:inherit;background:transparent;border:1px solid var(--line);border-radius:6px;padding:8px 10px;min-height:40px}select option{color:#0b0b0b;background:#fff}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px 28px}@media(max-width:560px){.two{grid-template-columns:1fr}}
h3{font-size:13px;font-weight:600;margin:0 0 4px}.a{display:grid;grid-template-columns:52px 1fr auto;gap:8px;align-items:center;border-top:1px solid var(--line);padding:4px 0}
.a .six img{width:34px;height:34px}.a b{font-size:16px;font-variant-numeric:tabular-nums}
.bar{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:end;gap:8px 20px;margin:30px 0 8px}.bar p{flex:1 1 320px}
.key{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--ink2)}.key i{width:100px;height:10px;border-radius:2px}
.wrap{overflow-x:auto}#m{min-width:700px;height:720px}.foot{font-size:12px;margin-top:8px}:focus-visible{outline:2px solid var(--ring,#257de0);outline-offset:2px}
</style></head><body>
<h2>Which team beats which</h2><p id="sub"></p>
<div class="ask"><label for="s">You face</label><select id="s"></select><div class="six" id="si"></div></div>
<div class="two"><div><h3>Teams that do best against it</h3><div id="good"></div></div><div><h3>Teams that do worst against it</h3><div id="bad"></div></div></div>
<div class="bar"><p>Read across a row: the number is how often that team beats the team above the column, in percent. The outlined column is the team you face; select any square to change it.</p>
<div class="key">20%<i id="ramp"></i>80%</div></div>
<div class="wrap"><div id="m"></div></div><p class="foot" id="foot"></p>
<script src="__ECHARTS__"></script><script>
const D=__DATA__,IMG=__SPRITES__,T=D.teams,n=T.length,$=id=>document.getElementById(id),root=document.documentElement;
const css=v=>getComputedStyle(root).getPropertyValue(v).trim(),nice=s=>s==="floetteeternal"?"Eternal Floette":s==="arcaninehisui"?"Hisuian Arcanine":s==="lycanrocdusk"?"Dusk Lycanroc":s[0].toUpperCase()+s.slice(1);
if(!css("--foreground"))root.classList.add("alone");
const pct=v=>Math.round(v*100),six=t=>`<div class="six">${t.species.map(s=>`<img src="${IMG[s]}" alt="${nice(s)}" title="${nice(s)}">`).join("")}</div>`;
const err=Math.round(196*Math.sqrt(.25/D.per_pair));let face=0,chart;
$("sub").textContent=`${D.is_top_subset?`The ${n} highest-ranked`:`${n} selected teams`} of ${D.ranked_teams} human-made teams, best first. Each pair played ${D.per_pair} Foul Play battles.`;
$("foot").textContent=`Each number is accurate to about ${err} points either way (95% range), so a matchup between ${50-err} and ${50+err} is roughly even. MB numbers are the team IDs in the VGCPastes sheet.`;
T.forEach((t,i)=>$("s").add(new Option(t.id,i)));
const list=(el,o)=>el.innerHTML=o.map(r=>`<div class="a"><span>${T[r].id}</span>${six(T[r])}<b>${pct(D.win_rate[r][face])}%</b></div>`).join("");
function pick(i){face=i;$("s").value=i;$("si").innerHTML=six(T[i]).slice(17,-6);const o=T.map((_,r)=>r).filter(r=>r!==i).sort((a,b)=>D.win_rate[b][i]-D.win_rate[a][i]);list($("good"),o.slice(0,3));list($("bad"),o.slice(-3).reverse());draw()}
function draw(){
 const ink=getComputedStyle(root).color,v=ink.match(/[\d.]+/g).map(Number),dark=/^rgb/.test(ink)?v[0]+v[1]+v[2]>380:v[0]>(v[0]>1?50:.5);
 const ramp=dark?["#eb6263","#383838","#338ced"]:["#ec4647","#efefef","#257de0"],bg=css("--background")||(dark?"#161615":"#fcfcfb");
 $("ramp").style.background=`linear-gradient(90deg,${ramp})`;
 const rich=z=>({id:{color:ink,fontSize:11,width:z?40:26,align:z?"left":"center",height:z?26:18},...Object.fromEntries(Object.keys(IMG).map(s=>[s,{width:z?24:26,height:z?24:26,backgroundColor:{image:IMG[s]}}]))});
 const axis={type:"category",data:T.map((_,i)=>String(i)),axisLine:{show:false},axisTick:{show:false}};
 const data=[];for(let r=0;r<n;r++)for(let c=0;c<n;c++)if(r!==c)data.push({value:[c,r,D.win_rate[r][c]],itemStyle:c===face?{borderColor:ink,borderWidth:1.5}:{},label:{formatter:String(pct(D.win_rate[r][c]))}});
 chart=chart||echarts.init($("m"),null,{renderer:"svg"});
 chart.setOption({backgroundColor:"transparent",animation:false,aria:{enabled:true,label:{description:"Win rate of each row team against each column team. The selector above lists the best and worst matchups for one team."}},
  grid:{left:190,right:2,top:182,bottom:2},
  xAxis:{...axis,position:"top",axisLabel:{interval:0,margin:4,lineHeight:26,formatter:i=>`{id|${T[i].id.slice(2)}}\n`+T[i].species.map(s=>`{${s}|}`).join("\n"),rich:rich(false)}},
  yAxis:{...axis,inverse:true,axisLabel:{interval:0,margin:4,formatter:i=>`{id|${T[i].id}}`+T[i].species.map(s=>`{${s}|}`).join(""),rich:rich(true)}},
  tooltip:{confine:true,backgroundColor:bg,borderColor:css("--line")||"#888",textStyle:{color:ink,fontSize:13},formatter:p=>{const[c,r]=p.value;return`<b>${T[r].id}</b> beats <b>${T[c].id}</b> ${pct(D.win_rate[r][c])}% of the time${six(T[r]).replaceAll("<img","<img width=32 height=32")}against${six(T[c]).replaceAll("<img","<img width=32 height=32")}`}},
  visualMap:{show:false,seriesIndex:0,min:.2,max:.8,dimension:2,inRange:{color:ramp}},
  series:[{type:"heatmap",data,itemStyle:{borderColor:bg,borderWidth:2,borderRadius:3},label:{show:true,fontSize:12,color:ink,textBorderWidth:0},emphasis:{itemStyle:{borderColor:ink,borderWidth:1.5}}}]},true);
}
$("s").onchange=e=>pick(+e.target.value);pick(0);chart.on("click",p=>{if(p.seriesType==="heatmap")pick(p.value[0])});
addEventListener("resize",()=>chart.resize());matchMedia("(prefers-color-scheme:dark)").addEventListener("change",draw);
new MutationObserver(draw).observe(root,{attributes:true,attributeFilter:["class","style","data-theme"]});
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--ranking", required=True, help="output of rank_human_teams.py report over all teams")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = load(a.db, a.ranking)
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(data, indent=1) + "\n")
    names = sorted({s for t in data["teams"] for s in t["species"]})
    sprites = {s: "data:image/png;base64," + base64.b64encode((SPRITES / f"{s}.png").read_bytes()).decode() for s in names}
    page = PAGE
    for mark, text in {"__ECHARTS__": ECHARTS, "__DATA__": json.dumps(data), "__SPRITES__": json.dumps(sprites)}.items():
        page = page.replace(mark, text)
    out.write_text(page)
    print(json.dumps({"teams": len(data["teams"]), "battles_per_pair": data["per_pair"]}))


if __name__ == "__main__":
    main()
