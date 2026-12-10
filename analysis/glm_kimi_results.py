"""Export or verify the final GLM/Kimi grid-fill results; no API calls.

python analysis/glm_kimi_results.py --study-root runs/glm-kimi-grid-2026-12-09
python analysis/glm_kimi_results.py --verify
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from voi_bench.evaluate import evaluate
from voi_bench.schema import load_tasks
OUT=ROOT/'logs/bundles/glm_kimi_grid_20261210'
OMIT={'transcript','system_prompt','skills','attempts','ledger_snapshot','last_context_count'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def summarize(provenance,episodes):
 tasks=load_tasks(ROOT/'data/eval_hard200.jsonl.gz')
 assert sha(ROOT/'data/eval_hard200.jsonl.gz')==provenance['task_sha256']
 rows=[]
 for cell in provenance['cells']:
  logs=[r for r in episodes if r['cell_model']==cell['cell_model'] and r['condition']==cell['condition']]
  assert len(logs)==len({r['task_id'] for r in logs})==200
  assert {r['task_id'] for r in logs}=={t.task_id for t in tasks}
  assert all(r['model']==cell['model'] for r in logs)
  report=evaluate(tasks,logs,n_boot=2000,seed=0);overall,=report['overall']
  counts=Counter(r['status'] for r in logs)
  rows.append({'model':cell['model'],'condition':cell['condition'],'task_set':'eval_hard200',
   'attempted':200,'completed':counts['completed'],'api_error':counts['api_error'],
   'cost_budget':counts['cost_budget'],'turn_limit':counts['turn_limit'],
   'norm_regret':overall['norm_regret'],'ci95_low':overall['norm_regret_ci95'][0],
   'ci95_high':overall['norm_regret_ci95'][1],
   'reported_usd':sum((r.get('usage') or {}).get('cost',0) or 0 for r in logs)})
 assert len(rows)==16 and sum(r['completed'] for r in rows)==3171
 return rows

def export(study):
 plan=json.loads((study/'plan.json').read_text());final=json.loads((study/'summary.json').read_text())
 assert final['written']==3200 and not final['runner_errors']
 cells=[];episodes=[]
 for c in plan['cells']:
  path=Path(c['settings']['out']);manifest=json.loads(path.with_suffix('.jsonl.manifest.json').read_text())
  records=[json.loads(s) for s in path.read_text().splitlines()]
  episodes.extend({**{k:v for k,v in r.items() if k not in OMIT},'cell_model':c['model'],'condition':c['skill']} for r in records)
  settings={k:v for k,v in manifest['settings'].items() if k not in {'tasks','out','skills'}}
  skill_path=ROOT/'skills/blind'/c['skill']/'skill.md'
  cells.append({'cell_model':c['model'],'model':settings['model'],'condition':c['skill'],
   'run_id':manifest['run_id'],'harness_source_sha256':manifest['source_sha256'],
   'versions':manifest['versions'],'settings':settings,'skill_path':str(skill_path.relative_to(ROOT)),
   'skill_sha256':sha(Path(c['settings']['skills'][0]))})
 provenance={'date':'2026-12-10','provider':'OpenRouter','repeats_per_condition':1,
  'task_sha256':sha(ROOT/'data/eval_hard200.jsonl.gz'),'cells':cells,'max_usd':plan['max_usd'],
  'bootstrap':{'unit':'group','n':2000,'seed':0},'utility_units':'mmol/g',
  'limitations':['All failed episodes retained; no failed task was replaced.',
   'Failures: 20 API errors, 7 budget interruptions, 2 turn limits. Infrastructure failures confound skill-effect interpretation.',
   'Request pacing and concurrency changed during execution. Settings record initial dispatch; actual capacity ranged from 1 to 8 episodes.',
   'Budget accounting was reconciled to personal-key actual usage after failed-request reservations overstated spend. Known 429 reservations were subsequently released.',
   'Reported episode charges exclude unsaved interrupted calls; historical estimated_cost_usd is not actual billing.',
   'No new no-skill controls: the LaTeX table uses existing references across configurations; differences are descriptive and have no new paired significance tests.']}
 rows=summarize(provenance,episodes)
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'episodes.jsonl.gz').open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:
   for r in episodes:z.write((json.dumps(r,sort_keys=True,allow_nan=False)+'\n').encode())
 provenance['episodes_sha256']=sha(OUT/'episodes.jsonl.gz')
 provenance['reported_episode_cost_usd']=sum(r['reported_usd'] for r in rows)
 save(OUT/'provenance.json',provenance)
 with (OUT/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 lines=['# GLM/Kimi missing-skill results','',
  'One run per condition on all 200 hard tasks: 11 GLM-5.4 skills and 5 Kimi K3.1 Pro skills.',
  f"3,200 attempted; 3,171 completed; reported episode charges ${provenance['reported_episode_cost_usd']:.6f} (shared cap $48).",'',
  '| Model | Skill | Regret | Completed | Reported USD |','| --- | --- | ---: | ---: | ---: |']
 for r in rows:lines.append(f"| {r['model']} | {r['condition']} | {r['norm_regret']:.3f} | {r['completed']}/200 | {r['reported_usd']:.3f} |")
 lines+=['','Lower regret is better. Individual-score intervals in `summary.csv` resample whole task groups 2,000 times, seed 0.',
  'These intervals are not paired skill-versus-baseline intervals.','']
 lines+=['- '+s for s in provenance['limitations']]
 lines+=['','Compact episodes preserve actions, usage and errors for offline rescoring. Full transcripts and credentials are excluded.',
  'The harness source was frozen from the v2b researcher snapshot; every cell records the exact source and skill hashes.',
  'The comparison table is `skill_results_updated.tex` at repository root.','','Verify offline:','',
  '```sh','python analysis/glm_kimi_results.py --verify','```','']
 (OUT/'README.md').write_text('\n'.join(lines))
 print('Exported',len(episodes),'episodes;',round(provenance['reported_episode_cost_usd'],6),'reported USD.')

def verify():
 provenance=json.loads((OUT/'provenance.json').read_text())
 assert sha(OUT/'episodes.jsonl.gz')==provenance['episodes_sha256']
 for c in provenance['cells']:assert sha(ROOT/c['skill_path'])==c['skill_sha256']
 with gzip.open(OUT/'episodes.jsonl.gz','rt') as f:episodes=[json.loads(s) for s in f]
 rows=summarize(provenance,episodes)
 with (OUT/'summary.csv').open() as f:expected=list(csv.DictReader(f))
 assert len(rows)==len(expected)
 for actual,saved in zip(rows,expected):
  for k,v in actual.items():
   if isinstance(v,(float,int)):assert math.isclose(v,float(saved[k]),rel_tol=1e-10,abs_tol=1e-12),(k,v,saved[k])
   else:assert v==saved[k]
 print('Verified all 3,200 episodes and 16 summary rows; no API calls.')

def main():
 parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
 mode.add_argument('--study-root',type=Path);mode.add_argument('--verify',action='store_true');args=parser.parse_args()
 if args.verify:verify()
 else:export(args.study_root)
if __name__=='__main__':main()
