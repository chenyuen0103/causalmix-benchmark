"""Build an offline, interactive Asia graph-edit example using CausalMix scores."""
import argparse
import json
from pathlib import Path

from causalmix import Suite, report, score
from causalmix.evaluate import edit_metrics


def build(root):
    suite = Suite(root)
    original = suite.load('asia', 'targets')
    edited = suite.load('asia', 'targets', world='modified')
    old, new = [set(map(tuple, graph['directed_edges'])) for graph in (original, edited)]
    edges = sorted(new - old) + sorted(old - new) + sorted(old & new)
    if len(edges) != 9 or len(new - old) != 1 or len(old - new) != 1:
        raise ValueError('This example expects the CausalMix-v1 Asia edit')
    scores = []
    for mask in range(1 << len(edges)):
        selected = [list(edge) for i, edge in enumerate(edges) if mask & (1 << i)]
        prediction = report(original['nodes'], selected, 'Interactive edge selection')
        result = score(prediction, edited)
        changes = edit_metrics(prediction, original, edited)
        scores.append([result['directed_f1'], result['shd'], changes['introduced_recall'],
                       changes['obsolete_retention'], changes['unchanged_recall']])
    data = dict(nodes=original['nodes'], edges=edges, scores=scores,
                original=sum(1 << i for i, edge in enumerate(edges) if edge in old),
                edited=sum(1 << i for i, edge in enumerate(edges) if edge in new))
    return PAGE.replace('__DATA__', json.dumps(data).replace('<', r'\u003c'))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CausalMix · Asia graph edits</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f4;color:#142f35;font:16px/1.45 system-ui,sans-serif}
main{max-width:1150px;margin:auto;padding:4vw 22px}header,nav,.legend{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #ccd7d4;padding-bottom:15px}
header b{font-size:19px}header span,h2{font-size:12px;letter-spacing:.12em;text-transform:uppercase}
h1{font-size:clamp(29px,4vw,46px);line-height:1.12;letter-spacing:-.045em;margin:30px 0 10px}
p{margin:0 0 20px;color:#465e63}button{font:inherit;font-weight:600;color:inherit;border:1px solid #aebfbd;
background:white;padding:9px 15px;border-radius:8px;cursor:pointer}
button[aria-pressed=true]{background:#123d44;color:white}button:hover,label:hover{background:#e4eeea}
.metrics,.work{display:grid;gap:14px;margin-top:18px}.metrics{grid-template-columns:repeat(5,1fr)}
article,aside,.metrics div{background:white;border:1px solid #dae2df;border-radius:14px;padding:17px}
.metrics div{font-size:14px;color:#465e63}.metrics strong{display:block;font-size:30px;color:#123d44;font-variant-numeric:tabular-nums}
.work{grid-template-columns:2.4fr 1fr}h2{margin:0 0 10px}svg{width:100%;display:block}
svg text{font:600 17px monospace;fill:#153e45;text-anchor:middle}
.legend{font-size:13px;justify-content:center}.legend b{margin-left:6px}.new{color:#00745f}.old{color:#aa4321}
label{display:flex;align-items:center;gap:8px;padding:6px;border-radius:5px;cursor:pointer;font:15px monospace}
input{accent-color:#124f53;width:17px;height:17px}aside h2:not(:first-child){margin-top:14px}
#note{margin:16px 0 0;padding:14px;border-radius:8px;background:#e3f2ed;color:#16483e}
footer{font-size:14px;margin:16px 0;color:#465e63}
@media(max-width:800px){.work{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}
.metrics div:last-child{grid-column:span 2}.metrics div,article{padding:10px}main{padding:18px 12px}}
</style></head>
<body><main>
<header><b>CausalMix</b><span>Asia &nbsp; / &nbsp; Graph edits</span></header>
<h1>Can a high score hide a missed edit?</h1>
<p>One parent of <b>either</b> changed. Start with the original graph, then adjust your prediction.
Every score compares your selection with the edited graph.</p>
<nav aria-label="Prediction presets"><button id="copy">Copy original</button>
<button id="correct">Match edited graph</button><button id="clear">Clear edges</button></nav>
<section class="metrics" aria-live="polite">
<div>Directed F1<strong></strong></div><div>Structural distance<strong></strong></div>
<div>Introduced recall<strong></strong></div><div>Obsolete retention<strong></strong></div>
<div>Unchanged recall<strong></strong></div></section>
<section class="work"><article><h2>Your prediction</h2>
<svg viewBox="0 0 660 390" role="img" aria-label="Selected directed edges in the Asia network"></svg>
<div class="legend"><b class="new">+ Introduced</b><b class="old">− Removed</b><b>Unchanged</b> · Dashed edges are unselected</div>
<p id="note" aria-live="polite"></p></article>
<aside id="choices" aria-label="Select predicted edges"></aside></section>
<footer>Introduced and unchanged recall measure the share of each group recovered.
Lower obsolete retention is better. Structural distance counts the edge edits needed to reach the target.
All 512 predictions over these nine edges were scored offline with CausalMix.</footer>
</main>
<script>
const data=__DATA__;
const pos={asia:[61,58],tub:[245,58],either:[420,160],xray:[595,66],
           smoke:[61,326],lung:[245,222],bronc:[332,340],dysp:[595,305]};
const colors=['#00745f','#aa4321','#47666d'];
const byId=id=>document.getElementById(id);
const checks=data.edges.map(([a,b],i)=>{
  const group=Math.min(i,2);
  if(i<3){
    const title=document.createElement('h2');
    title.textContent=['Introduced edge','Removed edge','Unchanged edges'][group];
    title.style.color=colors[group];
    byId('choices').append(title);
  }
  const label=document.createElement('label'), input=document.createElement('input');
  input.type='checkbox';
  input.onchange=()=>draw(checks.reduce((m,c,j)=>c.checked?m|(1<<j):m,0));
  label.append(input,a+' → '+b);
  byId('choices').append(label);
  return input;
});
function draw(mask){
  const [f1,shd,added,kept,same]=data.scores[mask];
  const pct=n=>(100*n).toFixed(n===0||n===1?0:1)+'%';
  const values=[pct(f1),shd,pct(added),pct(kept),pct(same)];
  document.querySelectorAll('.metrics strong').forEach((el,i)=>el.textContent=values[i]);
  for(const [id,key] of [['copy',data.original],['correct',data.edited],['clear',0]]){
    byId(id).setAttribute('aria-pressed',String(mask===key));
  }
  byId('note').textContent=mask===data.original?
    'Seven of eight edges still match. Copying the original misses the new edge and keeps the removed one.':
    mask===data.edited?'All eight target edges recovered. The removed edge is absent.':
    (added?'New edge recovered. ':'New edge missing. ')+(kept?'Removed edge still present. ':'Removed edge absent. ')+
    Math.round(same*7)+' of 7 unchanged edges recovered.';
  let svg='<defs>'+colors.map((c,i)=>`<marker id="tip${i}" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="${c}"/></marker>`).join('')+'</defs>';
  data.edges.forEach(([a,b],i)=>{
    const selected=Boolean(mask&(1<<i)),group=Math.min(i,2);
    checks[i].checked=selected;
    const [x,y]=pos[a],[u,v]=pos[b],dx=u-x,dy=v-y;
    const r=Math.min(47/Math.abs(dx),22/Math.abs(dy));
    svg+=`<line x1="${x}" y1="${y}" x2="${u-r*dx}" y2="${v-r*dy}" stroke="${colors[group]}" stroke-width="3" opacity="${selected?1:.33}" stroke-dasharray="${selected?'none':'6 6'}" marker-end="url(#tip${group})"/>`;
  });
  for(const name of data.nodes){
    const [x,y]=pos[name];
    svg+=`<rect x="${x-46}" y="${y-21}" width="92" height="42" rx="12" fill="#f2f7f6" stroke="#90aaa6"/><text x="${x}" y="${y+6}">${name}</text>`;
  }
  document.querySelector('svg').innerHTML=svg;
}
byId('copy').onclick=()=>draw(data.original);
byId('correct').onclick=()=>draw(data.edited);
byId('clear').onclick=()=>draw(0);
draw(data.original);
</script></body></html>
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(build(args.dataset), encoding='utf-8')
