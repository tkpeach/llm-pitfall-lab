#!/usr/bin/env python3
"""有界、可逐样例恢复的固定模型可解释性实验；C++ 执行模型，Python 准备与分析。"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone
from process import run

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = ROOT / 'runs/models/qwen35-4b-text-4bit'
WORK = ROOT / 'runs/interpretability/v1'
BINARY = ROOT / 'runs/build/tools/numerical_validation/qwen35/lab_qwen35_interpret'
PROMPT = ('从订单抽取六键JSON：order_id,product,quantity,unit_price_minor,currency,delivery_date。'
          '缺失为null，数量转整数，单价转分，币种仅明确时填CNY或USD。只输出JSON。')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ARTIFACT, local_files_only=True, trust_remote_code=False)


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / 'frozen-inputs.json'
    if path.exists():
        print('already frozen:', sha(path)); return
    tok = tokenizer()
    # 独立原创模板；未读取仓库的候选 test。顺序在模型运行前冻结。
    templates = [
        ('direct','explore','A-21','铅笔','支','订单{oid}，商品{product}，数量{q}{unit}。','请按订单{oid}提供{q}{unit}{product}。',''),
        ('direct','explore','B-42','橡皮','块','采购单{oid}：{product}；采购量{q}{unit}。','{q}{unit}{product}列在采购单{oid}。',''),
        ('direct','confirm','C-63','水杯','个','请登记{q}{unit}{product}；订单编号{oid}。','编号{oid}的订单需要{product}{q}{unit}。',''),
        ('direct','confirm','D-84','毛巾','条','{product}订{q}{unit}，对应单号{oid}。','本单编号{oid}，订购{q}{unit}{product}。',''),
        ('chinese','explore','E-15','笔记本','本','订单{oid}购买{product}{q}{unit}。','{q}{unit}{product}属于订单{oid}。',''),
        ('chinese','explore','F-36','文件夹','个','订货编号{oid}；订购{q}{unit}{product}。','这批{product}要{q}{unit}，订货编号{oid}。',''),
        ('chinese','confirm','G-57','收纳盒','个','为单号{oid}登记{product}，共{q}{unit}。','共需{q}{unit}{product}，单号为{oid}。',''),
        ('chinese','confirm','H-78','台灯','盏','订货单{oid}记录：{q}{unit}{product}。','{product}{q}{unit}，记入订货单{oid}。',''),
        ('distractor','explore','J-102','白纸','包','订单{oid}：{q}{unit}{product}。','{product}订{q}{unit}，订单{oid}。','单价人民币12元。'),
        ('distractor','explore','K-203','胶带','卷','编号{oid}采购{product}{q}{unit}。','要买{q}{unit}{product}，编号{oid}。','单价人民币15元。'),
        ('distractor','confirm','L-304','马克笔','支','发货单{oid}中有{q}{unit}{product}。','{product}数量为{q}{unit}，发货单{oid}。','单价人民币18元。'),
        ('distractor','confirm','M-405','信封','包','请将{product}{q}{unit}列入订单{oid}。','订单{oid}列出{q}{unit}{product}。','单价人民币21元。'),
    ]
    cases=[]
    for index,(category,split,oid,product,unit,template,paraphrase,extra) in enumerate(templates):
        group=f'g{index+1:02d}'
        def make(kind,n=2):
            q=('二' if n==2 else '三') if category=='chinese' else str(n)
            chosen=paraphrase if kind.startswith('para') else template
            actual_oid=oid+'X' if kind=='irrelevant' else oid
            text=chosen.format(oid=actual_oid,product=product,q=q,unit=unit)+extra
            gold={'order_id':actual_oid,'product':product,'quantity':n,
                  'unit_price_minor':None,'currency':None,'delivery_date':None}
            if extra:
                gold.update(unit_price_minor=(12+3*(index-8))*100,currency='CNY')
            removed=None
            if kind=='drop_quantity':
                removed=q+unit
                text=text.replace(removed,'',1)
                gold['quantity']=None
            if kind=='drop_order':
                removed=actual_oid
                text=text.replace(removed,'',1)
                gold['order_id']=None
            messages=[{'role':'system','content':PROMPT},{'role':'user','content':text}]
            rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            controlled=rendered+'{"quantity":'
            prefix=tok.encode(controlled,add_special_tokens=False)
            candidates=[]
            for ending in ('2,','3,','null,'):
                full=tok.encode(controlled+ending,add_special_tokens=False)
                if full[:len(prefix)]!=prefix:
                    raise ValueError('token boundary merges with controlled prefix')
                candidates.append(full[len(prefix):])
            ids=tok.encode(rendered,add_special_tokens=False)
            if max(len(prefix)+len(a)-1 for a in candidates)>128 or len(ids)>128:
                raise ValueError(f'{group}/{kind} exceeds 128-token bound')
            cases.append({'id':f'{group}-{kind}','group':group,'category':category,'split':split,
                          'kind':kind,'input':text,'gold':gold,'removed':removed,'messages':messages,
                          'rendered':rendered,'controlled_rendered':controlled,'tokens':prefix,
                          'generation_tokens':ids,'candidates':candidates})
        for kind,n in [('A',2),('B',3),('para_A',2),('para_B',3),('irrelevant',2),('drop_quantity',2),('drop_order',2)]:
            make(kind,n)
    frozen={'schema':1,'created_utc':datetime.now(timezone.utc).isoformat(),
            'source':'original synthetic inputs; no candidate test access',
            'review':'assistant semantic review; no independent human review; exploratory only',
            'protocol':{'candidate_texts':['2,','3,','null,'],'assistant_prefix':'{"quantity":',
                        'generation_limit':128,'worker_timeout_seconds':180,
                        'stable_pairs_required':5,'confirmation_pairs':6,
                        'final_readout_max_error':0.0,'same_input_score_tolerance':1e-6,
                        'layer_selection':'first and last layer satisfying explore 5/6 with paraphrase and nuisance controls; fallback 7,23',
                        'patch_site':'only last controlled-prefix token; candidate-specific full-sequence donor',
                        'paraphrase_clarification':'both 2 and 3 endpoints retained to test direction'},
            'artifact_manifest_sha256':sha(ARTIFACT/'artifact.json'),
            'tokenizer_sha256':{p.name:sha(p) for p in ARTIFACT.glob('*') if p.name in ['tokenizer.json','tokenizer_config.json','chat_template.jinja']},
            'cases':cases}
    write(path,frozen)
    print(json.dumps({'cases':len(cases),'max_tokens':max(len(c['tokens']) for c in cases),'sha256':sha(path)},ensure_ascii=False))


def execute(case, name, *, observed=True, generate=0, patch_layer=None, donor=None, save_donor=False):
    identity={'binary':sha(BINARY),'artifact_manifest':sha(ARTIFACT/'artifact.json'),
              'frozen_inputs':sha(WORK/'frozen-inputs.json')}
    request={k:case[k] for k in ('tokens','generation_tokens','candidates')}
    request.update(observed=observed,generate=generate)
    if save_donor:
        request['save_donor']=str(WORK/'donors'/f'{case["id"]}.safetensors')
        (WORK/'donors').mkdir(exist_ok=True)
    if patch_layer is not None:
        request.update(patch_layer=patch_layer,donor=str(donor))
    path=WORK/'results'/f'{name}.json'
    expected=hashlib.sha256(json.dumps({'identity':identity,'request':request},sort_keys=True).encode()).hexdigest()
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('request_sha256')!=expected:
            raise ValueError(f'result identity changed: {path}; choose a new version')
        if old['status']=='passed': return old
        raise ValueError(f'prior failed attempt retained at {path}')
    reqpath=WORK/'requests'/f'{name}.json'
    write(reqpath,request)
    cmd=[str(BINARY),str(ROOT),str(ARTIFACT),str(reqpath)]
    result={'id':case['id'],'name':name,'identity':identity,'request_sha256':expected,'command':cmd}
    try:
        done=run(cmd,timeout=180)
        result.update(returncode=done.returncode,stderr=done.stderr)
        if done.returncode:
            result.update(status='failed',stdout=done.stdout)
        else:
            result.update(status='passed',worker=json.loads(done.stdout))
            if observed and any(row['final_readout_max_error'] != 0 for row in result['worker']['scores']):
                result.update(status='failed',reason='final-layer readout must exactly reproduce scored logits')
    except subprocess.TimeoutExpired as exc:
        result.update(status='failed',reason='timeout; worker killed and reaped',timeout_seconds=exc.timeout)
    write(path,result)
    if result['status']!='passed': raise RuntimeError(f'worker failed: {path}')
    print(name,round(result['worker']['total_seconds'],2),'seconds',flush=True)
    return result


def baseline(split,limit):
    data=json.loads((WORK/'frozen-inputs.json').read_text())
    cases=[c for c in data['cases'] if c['split']==split]
    if limit: cases=cases[:limit]
    for case in cases:
        execute(case,case['id'],generate=128,save_donor=True)


def repeat():
    data=json.loads((WORK/'frozen-inputs.json').read_text())
    cases=[c for c in data['cases'] if c['group'] in ('g01','g05','g09') and c['kind'] in ('A','B')]
    for case in cases:
        for i in range(3):
            current=execute(case,f'{case["id"]}-repeat{i}',observed=False,generate=128)
            baseline=json.loads((WORK/'results'/f'{case["id"]}.json').read_text())
            delta=max(abs(a['logp']-b['logp']) for a,b in zip(current['worker']['scores'],baseline['worker']['scores'],strict=True))
            if current['worker']['generated']!=baseline['worker']['generated'] or delta>1e-6:
                raise ValueError(f'observation/repetition mismatch: {case["id"]}; delta={delta}')


def analyze():
    data=json.loads((WORK/'frozen-inputs.json').read_text())
    tok=tokenizer()
    results={}
    for c in data['cases']:
        p=WORK/'results'/f'{c["id"]}.json'
        if p.exists():
            r=json.loads(p.read_text())
            if r['status']=='passed': results[c['id']]=r
    scores={k:[x['logp'] for x in r['worker']['scores']] for k,r in results.items()}
    pairs=[]
    for group in sorted({c['group'] for c in data['cases']}):
        required=[f'{group}-{k}' for k in ('A','B','para_A','para_B','irrelevant')]
        if not all(k in results for k in required): continue
        def s(kind,layer=None):
            w=results[f'{group}-{kind}']['worker']['scores']
            return (w[0]['logp']-w[1]['logp']) if layer is None else w[0]['layers'][layer]['logp']-w[1]['layers'][layer]['logp']
        row={'group':group,'split':next(c['split'] for c in data['cases'] if c['group']==group),
             'score_A':s('A'),'score_B':s('B'),'effect':s('A')-s('B'),
             'paraphrase_effect':s('para_A')-s('para_B'),'nuisance':abs(s('A')-s('irrelevant')),
             'layers':[]}
        for layer in range(32):
            effect=s('A',layer)-s('B',layer)
            para=s('para_A',layer)-s('para_B',layer)
            nuisance=abs(s('A',layer)-s('irrelevant',layer))
            row['layers'].append({'layer':layer,'effect':effect,'paraphrase_effect':para,'nuisance':nuisance,
                                  'stable':effect>max(1e-6,nuisance) and para>1e-6})
        pairs.append(row)
    explore=[p for p in pairs if p['split']=='explore']
    selection=WORK/'selection.json'
    if len(explore)==6 and not selection.exists():
        candidates=[i for i in range(32) if sum(p['layers'][i]['stable'] for p in explore)>=5]
        selected=sorted(set([candidates[0],candidates[-1]])) if candidates else [7,23]
        write(selection,{'frozen_inputs_sha256':sha(WORK/'frozen-inputs.json'),'layers':selected,
                         'explore_stable_counts':[sum(p['layers'][i]['stable'] for p in explore) for i in range(32)],
                         'rule':data['protocol']['layer_selection'],'confirmation_inspected':False})
    predictions=[]; gold=[]
    for case in data['cases']:
        if case['id'] not in results: continue
        w=results[case['id']]['worker']
        text=tok.decode(w['generated'],skip_special_tokens=True)
        predictions.append({'id':case['id'],'output':text})
        gold.append({k:case[k] for k in ('id','input','gold')})
    write(WORK/'predictions.json',predictions); write(WORK/'gold.json',gold)
    evaluation=run([str(ROOT/'runs/build/pitfall-lab'),'evaluate','--gold',str(WORK/'gold.json'),
                    '--predictions',str(WORK/'predictions.json')]) if gold else None
    summary={'completed':len(results),'planned':len(data['cases']),'pairs':pairs,'scores':scores,
             'max_final_readout_error':max((x['final_readout_max_error'] for r in results.values() for x in r['worker']['scores']),default=None),
             'max_worker_seconds':max((r['worker']['total_seconds'] for r in results.values()),default=None),
             'max_mlx_peak_bytes':max((r['worker']['mlx_peak_bytes'] for r in results.values()),default=None),
             'max_rss_bytes':max((r['worker']['max_rss_bytes'] for r in results.values()),default=None)}
    if evaluation:
        if evaluation.returncode: raise RuntimeError(evaluation.stderr)
        summary['evaluation']=json.loads(evaluation.stdout)
    summary['repetitions']=[]
    for path in sorted((WORK/'results').glob('*-repeat*.json')):
        current=json.loads(path.read_text())
        if current['status']!='passed':
            raise ValueError(f'failed repetition: {path}')
        base=results[current['id']]['worker']
        row=current['worker']
        summary['repetitions'].append({
            'name':current['name'],'generated_equal':row['generated']==base['generated'],
            'score_max_error':max(abs(a['logp']-b['logp']) for a,b in zip(row['scores'],base['scores'],strict=True)),
            'worker_seconds':row['total_seconds'],'scoring_seconds':row['scoring_seconds'],
            'baseline_scoring_seconds':base['scoring_seconds'], 'mlx_peak_bytes':row['mlx_peak_bytes']})
    summary['patches']=[]
    for path in sorted((WORK/'results').glob('*-patch*.json')):
        current=json.loads(path.read_text())
        if current['status']!='passed':
            raise ValueError(f'failed intervention: {path}')
        group,layer,giver,_,receiver=current['name'].split('-')
        score=lambda worker:worker['scores'][0]['logp']-worker['scores'][1]['logp']
        base=score(results[f'{group}-{receiver}']['worker'])
        donor_score=score(results[f'{group}-{giver}']['worker'])
        patched=score(current['worker'])
        summary['patches'].append({'name':current['name'],'group':group,'layer':int(layer[5:]),
                                   'giver':giver,'receiver':receiver,'baseline':base,'donor':donor_score,
                                   'patched':patched,'effect':patched-base,
                                   'recovery':(patched-base)/(donor_score-base) if abs(donor_score-base)>1e-6 and giver!=receiver else None})
    write(WORK/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('pairs','scores','evaluation','repetitions','patches')},indent=2))


def patch(split):
    data=json.loads((WORK/'frozen-inputs.json').read_text())
    selection=json.loads((WORK/'selection.json').read_text())
    lookup={c['id']:c for c in data['cases']}
    for group in sorted({c['group'] for c in data['cases'] if c['split']==split}):
        for layer in selection['layers']:
            # B→B先核对无操作；para_B→B同为3，irrelevant→A同为2。
            for giver,receiver in [('B','B'),('A','B'),('B','A'),('para_B','B'),('irrelevant','A')]:
                case=lookup[f'{group}-{receiver}']
                donor=WORK/'donors'/f'{group}-{giver}.safetensors'
                name=f'{group}-patch{layer}-{giver}-to-{receiver}'
                result=execute(case,name,observed=False,patch_layer=layer,donor=donor)
                if giver==receiver:
                    baseline=json.loads((WORK/'results'/f'{case["id"]}.json').read_text())
                    error=max(abs(a['logp']-b['logp']) for a,b in zip(result['worker']['scores'],baseline['worker']['scores'],strict=True))
                    if error>1e-6:
                        raise ValueError(f'no-op intervention changed score: {name}; error={error}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','baseline','repeat','analyze','patch'])
    parser.add_argument('--split',choices=['explore','confirm'],default='explore')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.stage=='prepare': prepare()
    elif args.stage=='baseline': baseline(args.split,args.limit)
    elif args.stage=='repeat': repeat()
    elif args.stage=='analyze': analyze()
    elif args.stage=='patch': patch(args.split)

if __name__=='__main__': main()
