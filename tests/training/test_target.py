#!/usr/bin/env python3
"""D5 固定场景验收及容器通过后的训练语义破坏用例；调用独立工具与正式恢复。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/numerical_validation/qwen35'))
from process import run,require_success


def rejections(directory,artifact,binary,report):
 import mlx.core as mx
 source=Path(report['workers']['paused']['result']['checkpoint']) if 'checkpoint' in report['workers']['paused']['result'] else None
 if source is None:
  request=json.loads((directory/'paused.request.json').read_text())
  source=ROOT/'runs/checkpoints'/request['checkpoint']
 result={}
 with tempfile.TemporaryDirectory(prefix='d5-rejection-',dir=ROOT/'runs/checkpoints') as temporary:
  parent=Path(temporary)
  for case in ('missing-moment','moment-dtype','rng-layout','history-progress','sample-position','nonfinite','negative-variance','optimizer-config'):
   clone=parent/case;shutil.copytree(source,clone)
   tensors=mx.load(str(clone/'training.safetensors'))
   moment=next(k for k in tensors if k.startswith('adam.m.'))
   variance=next(k for k in tensors if k.startswith('adam.v.'))
   if case=='missing-moment':del tensors[moment]
   elif case=='moment-dtype':tensors[moment]=tensors[moment].astype(mx.bfloat16)
   elif case=='rng-layout':tensors['rng_key']=mx.zeros((1,),mx.uint32)
   elif case=='history-progress':tensors['losses']=mx.zeros((2,),mx.float32)
   elif case=='sample-position':tensors['sample_ids']=mx.array([2],mx.int32)
   elif case=='nonfinite':tensors[moment]=mx.full(tensors[moment].shape,float('nan'))
   elif case=='negative-variance':tensors[variance]=mx.full(tensors[variance].shape,-1.0)
   else:
    control=json.loads((clone/'control.json').read_text());control['state']['optimizer']['learning_rate']*=2
    (clone/'control.json').write_text(json.dumps(control))
   if case!='optimizer-config':mx.save_safetensors(str(clone/'training.safetensors'),tensors)
   expected={'missing-moment':'optimizer count','moment-dtype':'optimizer name/shape/dtype','rng-layout':'progress/RNG','history-progress':'history dtype/shape','sample-position':'data position mismatch','nonfinite':'state nonfinite','negative-variance':'negative Adam','optimizer-config':'optimizer configuration mismatch'}[case]
   # 容器摘要重新计算，以验证语义层拒绝，不能只由 SHA 失配替代。
   manifest=json.loads((clone/'manifest.json').read_text())
   for entry in manifest['files']:
    data=(clone/entry['name']).read_bytes();entry.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
   (clone/'manifest.json').write_text(json.dumps(manifest))
   # 发布目录只接受一级显式名称；将测试拥有的副本移入检查点根。
   published=ROOT/'runs/checkpoints'/(parent.name+'-'+case)
   clone.rename(published)
   try:
    request=directory/(case+'.request.json');output=directory/(case+'.safetensors')
    request.write_text(json.dumps({'action':'restore','resume':published.name,'output':str(output)}))
    completed=run([str(binary),str(ROOT),str(artifact),str(directory/'data.json'),str(directory/'config.json'),str(request)],timeout=90)
    assert completed.returncode!=0 and not output.exists(),(case,completed.stdout,completed.stderr)
    assert expected in completed.stderr,(case,completed.stderr)
    result[case]={'returncode':completed.returncode,'stderr':completed.stderr.strip()}
   finally:shutil.rmtree(published)
 return result


def main():
 p=argparse.ArgumentParser()
 for key in ('artifact','binary','report'):p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args();a.binary=a.binary.resolve();a.artifact=a.artifact.resolve()
 # 新目录保留成功/失败输入与报告；不覆盖旧检查点。
 directory=Path(tempfile.mkdtemp(prefix='d5-target-',dir=ROOT/'runs'))/'validation'
 tool=ROOT/'tools/numerical_validation/qwen35/training.py'
 for action in ('prepare','run'):
  completed=run([sys.executable,str(tool),action,'--directory',str(directory),'--artifact',str(a.artifact),'--binary',str(a.binary)],timeout=600)
  require_success(completed,'D5 '+action)
 report=json.loads((directory/'report.json').read_text());assert report['status']=='passed'
 samples=json.loads((directory/'data.json').read_text())['samples']
 assert len(samples)==2 and all(len(s['tokens'])==23 and s['prompt_length']==22 and s['mask']==[0.0]*21+[1.0,1.0] for s in samples)
 checks=report['checks'];assert len(checks['reference_gradient'])==65 and len(checks['reference_update'])==195
 assert len(checks['adapter_reload'])==130 and len(checks['new_process_resume'])==195
 assert report['workers']['paused']['result']['step']==1
 assert report['workers']['continuous']['result']['step']==report['workers']['resumed']['result']['step']==3
 assert report['workers']['step']['result']['frozen_parameters_equal']==924
 import mlx.core as mx
 initial=mx.load(str(directory/'initial.safetensors'));trained=mx.load(str(directory/'continuous.safetensors'))
 gradients=mx.load(str(directory/'step.safetensors.grad.safetensors'))
 for name,value in initial.items():
  if name.endswith('.lora_a'):assert mx.all(gradients[name]==0).item(),name
  else:assert mx.all(value==0).item() and mx.any(gradients[name]!=0).item(),name
 for name,value in initial.items():
  assert not mx.array_equal(value,trained['adapter.'+name]).item(),name
 report['checks']['both_factors_updated']=64
 report['checks']['semantic_restore_rejections']=rejections(directory,a.artifact,a.binary,report)
 a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print('PASS D5: 64 gradients, 195 update/resume arrays, adapter reload, real SIGINT exit, eight semantic rejections')

if __name__=='__main__':main()
