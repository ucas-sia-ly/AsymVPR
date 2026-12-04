"""Independent students for final-epoch 1:8 and 1:1 teachers; serial Trainroom jobs.

Default freezes a plan only. --execute runs day compatibility -> initial five-set
evaluation -> full 61,984-pair night adaptation and fixed final evaluation.
Resume repeats neither completed optimization nor a known active child.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/admin123/miniconda3/envs/boq/bin/python'
TRAINROOM = Path('/home/admin123/.codex/skills/local-training-terminal/scripts/trainroom.py')
TEACHERS = {
    '1to8': ROOT/'runs/boq_checkpoint_quality_unfiltered_v1/trials/all/final.pt',
    '1to1': ROOT/'runs/boq_checkpoint_ratios_v1/trials/r1/final.pt',
}
STOP = False


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value, frozen=False):
    path = Path(path)
    if frozen and path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen experiment identity changed: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def prepare(output):
    base = json.loads((ROOT/'configs/boq_b2.json').read_text())
    night_base = json.loads((ROOT/'configs/boq_b2_gsv_night_final.json').read_text())
    source_summary = ROOT/'runs/boq_b2_gsv_night_final/inputs/summary.json'
    split = json.loads(source_summary.read_text())
    if (split['total'],split['train'],split['val']) != (61984,58885,3099):
        raise ValueError('Expected the frozen 61,984-pair release')
    manifest = json.loads((ROOT/'artifacts/gallery_cache/manifest.json').read_text())
    jobs=[]
    for arm,teacher in TEACHERS.items():
        if not teacher.is_file(): raise FileNotFoundError(teacher)
        # Each final export is bound to its original ten-epoch training receipt.
        completed=json.loads((teacher.parent/'completed.json').read_text())
        teacher_sha=sha(teacher)
        if completed.get('epochs') != 10 or completed.get('steps') != 4890 or completed.get('final_sha256') != teacher_sha:
            raise ValueError(f'Final teacher export does not match completion receipt: {teacher}')
        folder=output/arm
        day=dict(base,teacher_weights=str(teacher),cache_dir=str(folder/'day_cache'),
                 output_dir=str(folder/'day/train'),seed=2026,num_workers=2,
                 cpu_threads=6,extract_batch_size=64,bounded_training_features=True)
        night=dict(night_base,teacher_weights=str(teacher),seed=2026,
                   cache_dir=day['cache_dir'],base_cache=day['cache_dir'],
                   output_dir=str(folder/'night/train'),init_checkpoint=str(folder/'day/train/best.pt'),
                   input_dir=str(folder/'inputs'),night_teacher_cache=str(folder/'night_cache/night_teacher.npy'),
                   eval_cache_dir=str(folder/'night_cache/eval'),
                   msls_gallery_cache=str(folder/'initial_cache/msls/gallery.npy'),
                   initial_evaluation_cache=str(folder/'initial_cache'),
                   initial_evaluation_summary=str(folder/'initial_evaluation/summary.json'),
                   num_workers=2,train_num_workers=2,snapshot_workers=1,cpu_threads=6,
                   extract_batch_size=64,bounded_training_features=True)
        dc,nc=folder/'day.json',folder/'night.json'
        write(dc,day,True);write(nc,night,True)
        day_steps=math.ceil(manifest['num_images']/day['batch_size'])*day['epochs']
        night_steps=math.ceil(split['train']/night['night_batch_size'])*night['epochs']
        jobs.append(dict(arm=arm,teacher=str(teacher),teacher_sha256=teacher_sha,
                         day_config=str(dc),night_config=str(nc),
                         day_config_sha256=sha(dc),night_config_sha256=sha(nc),
                         day_steps=day_steps,night_steps=night_steps))
    sources=['reproduction/'+s for s in ('run.py','night_train.py','feature_io.py','night_data.py',
        'night_eval.py','night_objective.py','asym_model.py','data.py','evaluate.py','night_finalize.py',
        'ratio_teacher_students.py')]+['src/boq.py','src/backbones.py']
    plan=dict(schema=1,jobs=jobs,generated_pairs=61984,train_pairs=58885,val_pairs=3099,
              split_manifest_sha256=split['manifest_sha256'],seed=2026,
              student='EfficientViT-B2-BoQ',descriptor_dim=12288,precision='float32',
              protocol='independent teacher-specific day compatibility, then mixed night/day replay; teachers are final epoch, not best',
              source_sha256={name:sha(ROOT/name) for name in sources})
    write(output/'plan.json',plan,True)
    return plan


def commands(job):
    folder=Path(job['day_config']).parent
    evaluate=[PYTHON,'-B','-u','-m','reproduction.evaluate','--config',job['day_config'],
        '--checkpoint',str(folder/'day/train/best.pt'),'--dataset','all',
        '--cache-dir',str(folder/'initial_cache'),'--output-dir',str(folder/'initial_evaluation'),
        '--batch-size','64','--workers','2','--cpu-threads','6']
    return [('day',[PYTHON,'-B','-u','-m','reproduction.run','--config',job['day_config'],'--stage','all'],job['day_steps']),
            ('initial_eval',evaluate,None),
            ('night',[PYTHON,'-B','-u','-m','reproduction.night_train','--config',job['night_config'],'--stage','all'],job['night_steps'])]


def client():
    spec=importlib.util.spec_from_file_location('local_trainroom',TRAINROOM)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.Client(mod.DEFAULT_APP,8765)


def run(output,plan):
    global STOP
    def stop(*_):
        global STOP
        STOP=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    lock=(output/'.queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    api=client();api.ensure()
    state_path=output/'queue.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {'jobs':{}}
    for job in plan['jobs']:
        for name,command,total in commands(job):
            key=job['arm']+'/'+name
            previous=state['jobs'].get(key,{})
            if previous.get('status')=='completed':continue
            if STOP:raise SystemExit(130)
            run_id=previous.get('run_id')
            if run_id:
                old=api.request('/api/run?id='+run_id)
                if old['status'] not in ('running','starting','stopping'):
                    if old.get('exit_code') == 0:
                        previous['status']='completed';write(state_path,state);continue
                    # An explicit rerun of this queue resumes the saved child state.
                    run_id=None
            if not run_id:
                label={'day':'白天兼容蒸馏','initial_eval':'白天学生固定评测','night':'全量夜图蒸馏与最终评测'}[name]
                title=f'AsymVPR · 教师生成比{job["arm"].replace("to",":")}末轮 · B2{label}'
                unit='asym-ratio-students-'+job['arm']+'-'+name.replace('_','-')+'-'+str(time.time_ns())
                wrapped=['/usr/bin/env','OMP_NUM_THREADS=6','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=6',
                         'HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1',
                         '/usr/bin/systemd-run','--user','--scope','--quiet','--unit='+unit,
                         '-p','MemoryHigh=8G','-p','MemoryMax=10G','-p','MemorySwapMax=0',*command]
                launched=api.request('/api/launch',dict(name=title,command=shlex.join(wrapped),cwd=str(ROOT),total_steps=total))
                run_id=launched['id']
                state['jobs'][key]={'run_id':run_id,'status':'running','command':command}
                state['active']=key;write(state_path,state)
                api.request('/api/annotate',dict(id=run_id,project='AsymVPR',tags=['新教师蒸馏',job['arm'],name]))
                print(f'Started {key}: {run_id}',flush=True)
            while True:
                detail=api.request('/api/run?id='+run_id)
                if STOP and detail['status'] in ('running','starting'):
                    api.request('/api/stop',dict(id=run_id))
                if detail['status'] not in ('running','starting','stopping'):
                    status='completed' if detail.get('exit_code')==0 else detail['status']
                    state['jobs'][key].update(status=status,exit_code=detail.get('exit_code'))
                    write(state_path,state)
                    if status!='completed' or STOP:raise SystemExit(130 if STOP else 1)
                    break
                time.sleep(15)
    state['status']='completed';state['active']=None;write(state_path,state)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'runs/student_ratio_teachers_v1')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    output=a.output.resolve();plan=prepare(output)
    if a.execute:run(output,plan)
    else:print(json.dumps(plan,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
