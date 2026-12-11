"""Prepare and run the selected SALAD counterpart of the retained BoQ recipe."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

from reproduction.benchmarks import sha256
from reproduction.evaluate import atomic_json

ROOT = Path(__file__).resolve().parents[1]
HELPER = Path.home()/'.codex/skills/local-training-terminal/scripts/trainroom.py'
STOP = False


def read(path):
    return json.loads(Path(path).read_text())


def prepared(config_file):
    setting = read(config_file)
    root = ROOT/setting['run_root']
    root.mkdir(parents=True, exist_ok=True)
    selected = read(setting['selection_config'])
    if sha256(selected['train_selection']) != selected['train_selection_sha256']:
        raise ValueError('Filtered membership checksum changed')
    old_index = Path(selected['base_cache'])
    cache = root/'shared/day_cache'
    cache.mkdir(parents=True, exist_ok=True)
    for name in ('manifest.json','paths.npy','labels.npy','offsets.npy','place_keys.json'):
        destination = cache/name
        if destination.exists():
            if sha256(destination) != sha256(old_index/name):
                raise ValueError(f'SALAD source-image index differs from BoQ: {name}')
        else:
            shutil.copy2(old_index/name, destination)
    common = {k:setting[k] for k in ('salad_source','teacher_weights','descriptor_dim',
                                    'salad_num_clusters','salad_cluster_dim','salad_token_dim')}
    common['aggregation'] = 'salad'
    def convert(config):
        config = dict(config, **common)
        for key in ('proj_channels','num_queries','num_layers'):
            config.pop(key, None)
        return config
    teacher = convert(read(ROOT/'configs/teacher_1to8.json'))
    for key in ('input_dir','base_cache','night_release_root','gsv_root',
                'train_selection','train_selection_sha256'):
        teacher[key]=selected[key]
    teacher.update(init_checkpoint=setting['teacher_weights'], epochs=setting['teacher_epochs'],
                   output_dir=str(root/'teacher/train'), selection_config=setting['selection_config'])
    atomic_json(root/'teacher.json', teacher)
    configurations = {'teacher': teacher}
    for name, variant in setting['students'].items():
        directory = root/name
        directory.mkdir(exist_ok=True)
        day = convert(read(ROOT/f'configs/{name}/day.json'))
        day.update(variant, epochs=setting['day_epochs'], cache_dir=str(cache),
                   output_dir=str(directory/'day/train'), bounded_training_features=True,
                   num_workers=2, cpu_threads=4)
        night = convert(read(ROOT/'runs/retrain_filtered_fixed070_20261208'/name/'night.json'))
        night.update(variant, epochs=setting['night_epochs'], output_dir=str(directory/'night/train'),
                     cache_dir=str(cache), base_cache=str(cache), snapshot_base_cache=str(old_index),
                     init_checkpoint=str(directory/'day/train/best.pt'),
                     input_dir=selected['input_dir'], train_selection=selected['train_selection'],
                     train_selection_sha256=selected['train_selection_sha256'],
                     initial_evaluation_cache=str(root/'shared/initial_cache'),
                     initial_evaluation_summary=str(directory/'initial_evaluation/summary.json'),
                     msls_gallery_cache=str(root/'shared/initial_cache/msls/gallery.npy'),
                     night_teacher_cache=str(root/'shared/night_teacher.npy'),
                     eval_cache_dir=str(root/'shared/night_eval'),
                     transfer_cache_dir=str(root/'shared/transfer_cache'),
                     experiment=f'salad_{name}_filtered_fixed_070',
                     gsv_camera=setting['gsv_camera'], fixed_night_teacher_weight=setting['fixed_night_teacher_weight'],
                     night_loss_weight=setting['night_loss_weight'], replay_loss_enabled=setting['replay_loss_enabled'])
        configurations[name] = {'day':day, 'night':night}
        atomic_json(directory/'day.json', day)
        atomic_json(directory/'night.json', night)
    gallery = dict(configurations['mobilevitv2']['night'])
    gallery['output_dir'] = str(root/'day_teacher')
    atomic_json(root/'day_teacher.json', gallery)
    meta = read(cache/'manifest.json')
    stages = []
    def add(key, label, argv, marker, kind, steps):
        stages.append(dict(key=key, name=f'AsymVPR · SALAD · {label}', argv=argv,
                           marker=str(marker), kind=kind, total_steps=steps))
    chain = ['-m','reproduction.conditional_chain_eval']
    add('teacher_train','筛后1:8教师训练',['-m','reproduction.teacher_train','--config',str(root/'teacher.json')],
        root/'teacher/train/completed.json','training',4890)
    add('teacher_eval','1:8教师最优与末轮夜测',chain+['teacher','--root',str(root/'teacher'),'--config',str(root/'teacher.json')],
        root/'teacher/teacher_transfer/summary.json','evaluation',16)
    add('teacher_features','纯白天教师特征与地理统计',['-m','reproduction.salad_experiment','bank','--root',str(root)],
        cache/'bank_complete.json','preparation',meta['num_images'])
    for name in setting['students']:
        directory = root/name
        label = 'EfficientViT-B2' if name=='efficientvit_b2' else 'MobileViTv2'
        add(name+'_day_train',label+'日间蒸馏初始化',['-m','reproduction.run','--config',str(directory/'day.json'),'--stage','train'],
            directory/'day/train/completed.json','training',math.ceil(meta['num_images']/64)*setting['day_epochs'])
        add(name+'_initial',label+'初始化与MSLS图库校验',['-m','reproduction.evaluate','--config',str(directory/'night.json'),
            '--checkpoint',str(directory/'day/train/best.pt'),'--dataset','msls',
            '--cache-dir',str(root/'shared/initial_cache'),'--query-cache-dir',str(directory/'initial_cache'),
            '--output-dir',str(directory/'initial_evaluation'),
            '--workers','2','--batch-size','32','--bounded-host-search','--reference-chunk','1024'],
            directory/'initial_evaluation/summary.json','evaluation',1)
        add(name+'_baseline',label+'日间初始八项夜测',chain+['baseline','--root',str(directory)],
            directory/'baseline_transfer/summary.json','evaluation',8)
        add(name+'_night_prepare',label+'夜间教师目标与开发集准备',['-m','reproduction.night_train',
            '--config',str(directory/'night.json'),'--stage','prepare'],root/'shared/night_teacher.progress.json','preparation',None)
        add(name+'_night_train',label+'固定0.7完整夜间蒸馏',['-m','reproduction.night_train',
            '--config',str(directory/'night.json'),'--stage','train','--skip-final-evaluation'],
            directory/'night/train/completed.json','training',17080)
        add(name+'_night_eval',label+'最优与末轮八项夜测',chain+['student','--root',str(directory)],
            directory/'student_transfer/summary.json','evaluation',16)
    add('day_teacher_eval','纯白天教师八项夜测',chain+['gallery','--root',str(root/'day_teacher'),
        '--config',str(root/'day_teacher.json')],root/'day_teacher/gallery_transfer/summary.json','evaluation',8)
    comparison = ROOT/setting['resume_comparison']
    if comparison.is_file():
        add('anyloc_resume','继续已暂停的AnyLoc八项夜测',[str(comparison)],
            comparison.parent/'anyloc/summary.json','evaluation',8)
        stages[-1]['name']='AsymVPR · AnyLoc · SALAD统一队列中续测'
    plan = dict(schema=1, root=str(root), source_config=str(Path(config_file).resolve()),
                source_config_sha256=sha256(config_file), teacher_weights=setting['teacher_weights'],
                teacher_sha256=sha256(setting['teacher_weights']), dimension=8448,
                training_jobs=5, selected_pairs=54632, val_pairs=3099,
                train_selection_sha256=selected['train_selection_sha256'],
                policy='pure-day teacher frozen for both students; night-adapted teacher is a separate control',
                excluded=['adaptive fusion','weight sweep','degradation ablation','replay ablation'], stages=stages)
    target=root/'plan.json'
    if target.exists() and read(target)!=plan:
        raise ValueError('Existing SALAD plan differs; inspect before replacing it')
    atomic_json(target, plan)
    print(json.dumps({'root':str(root),'training_jobs':5,'stages':len(stages),'descriptor_dim':8448},ensure_ascii=False))
    return plan


def source_identity(root):
    config=read(Path(root)/'mobilevitv2/night.json')
    from reproduction.night_train import source_identity as night_sources
    result=night_sources(config)
    for name in ('reproduction/salad_experiment.py','reproduction/salad_checks.py',
                 'reproduction/teacher_train.py','reproduction/teacher_model.py',
                 'reproduction/conditional_chain_eval.py'):
        result[name]=sha256(name)
    for path in [Path(root)/'plan.json',Path(root)/'teacher.json',Path(root)/'day_teacher.json',
                 Path(root)/'efficientvit_b2/day.json',Path(root)/'efficientvit_b2/night.json',
                 Path(root)/'mobilevitv2/day.json',Path(root)/'mobilevitv2/night.json',
                 Path(config['teacher_weights']),Path(config['train_selection'])]:
        result[str(path)]=sha256(path)
    for stage in read(Path(root)/'plan.json')['stages']:
        if stage['argv'][0].endswith('.py'):
            result[stage['argv'][0]]=sha256(stage['argv'][0])
    return result


def prepare_bank(root):
    from reproduction import run
    from reproduction.data import manifest
    from reproduction.monitoring import TrainingLogger
    config=read(Path(root)/'efficientvit_b2/day.json')
    run.configure_cuda()
    signal.signal(signal.SIGINT,run.request_stop)
    signal.signal(signal.SIGTERM,run.request_stop)
    import torch
    torch.set_num_threads(config['cpu_threads'])
    meta=manifest(config['gsv_root'],config['cache_dir'])
    with TrainingLogger(config={'stage':'salad_frozen_bank','teacher_sha256':sha256(config['teacher_weights'])},
                        total_steps=None) as logger:
        run.prepare(config,logger,meta)


def summarize(root):
    root=Path(root)
    rows=[]
    for name,folder,labels in [('day_teacher','gallery_transfer',['day_teacher']),
                               ('teacher','teacher_transfer',['new_best','new_last'])]:
        path=root/name/folder/'summary.json'
        if path.exists():
            value=read(path)
            for label in labels:
                metrics={k:v[label]['metrics_percent'] for k,v in value['results'].items() if label in v}
                rows.append(dict(model=name,checkpoint=label,status=value['status'],metrics=metrics,
                    mean={key:sum(m[key] for m in metrics.values())/8 for key in ('R@1','R@5','R@10')}
                    if value['status']=='complete' and len(metrics)==8 else None))
    for name in ('efficientvit_b2','mobilevitv2'):
        for folder,labels in [('baseline_transfer',['day_initial']),('student_transfer',['new_best','new_last'])]:
            path=root/name/folder/'summary.json'
            if not path.exists():continue
            value=read(path)
            for label in labels:
                metrics={k:v[label]['metrics_percent'] for k,v in value['results'].items() if label in v}
                rows.append(dict(model=name,checkpoint=label,status=value['status'],metrics=metrics,
                    mean={key:sum(m[key] for m in metrics.values())/8 for key in ('R@1','R@5','R@10')}
                    if value['status']=='complete' and len(metrics)==8 else None))
    atomic_json(root/'comparison.json',dict(aggregation='salad',rows=rows))


def verify_stage_result(stage):
    path=Path(stage['marker'])
    if not path.is_file():
        raise RuntimeError('Completed job has no completion marker')
    if stage['kind']!='evaluation':
        return
    result=read(path)
    if stage['key'].endswith('_initial'):
        # reproduction.evaluate has a datasets schema, rather than the night
        # evaluator's status schema. Verify the exact student/teacher pairing.
        config_path=path.parents[1]/'night.json'
        config=read(config_path)
        expected=dict(checkpoint_sha256=sha256(config['init_checkpoint']),
                      teacher_sha256=sha256(config['teacher_weights']),
                      config_sha256=sha256(config_path))
        if any(result.get(k)!=v for k,v in expected.items()) or set(result.get('datasets',{}))!={'msls'}:
            raise RuntimeError('Incomplete or incompatible initial MSLS evaluation')
        metrics=result['datasets']['msls'].get('metrics_percent',{})
        if (set(metrics)!={'R@1','R@5','R@10'} or not all(math.isfinite(v) for v in metrics.values())
                or not 0<=metrics['R@1']<=metrics['R@5']<=metrics['R@10']<=100):
            raise RuntimeError('Invalid initial MSLS Recall')
    elif result.get('status')!='complete':
        raise RuntimeError('Incomplete evaluation must not advance the queue')


def queue(root):
    from reproduction.monitoring import TrainingLogger
    root=Path(root);plan=read(root/'plan.json');ready=read(root/'checks/ready.json')
    if ready['status']!='passed' or ready['source_identity']!=source_identity(root):
        raise ValueError('All current SALAD checks must pass before any queued job starts')
    state_path=root/'queue.json'
    state=read(state_path) if state_path.exists() else dict(status='running',stages={})
    def stop(*_):
        global STOP
        STOP=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    with TrainingLogger(config={'stage':'salad_matched_queue','training_jobs':5},total_steps=len(plan['stages'])) as logger:
        for index,stage in enumerate(plan['stages']):
            if source_identity(root)!=ready['source_identity']:
                raise ValueError('SALAD source changed after preflight')
            entry=state['stages'].setdefault(stage['key'],{})
            state.update(status='running',current_stage=stage['key']);atomic_json(state_path,state)
            if not entry.get('run_id'):
                command=[sys.executable,str(HELPER),'launch','--cwd',str(ROOT),'--name',stage['name']]
                if stage['total_steps'] is not None:command+=['--total-steps',str(stage['total_steps'])]
                command+=['--','/usr/bin/env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=4',
                    'HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','PYTHONDONTWRITEBYTECODE=1',
                    '/usr/bin/systemd-run','--user','--scope','--quiet','-p','MemoryHigh=9G',
                    '-p','MemoryMax=12G','-p','MemorySwapMax=0',sys.executable,'-B','-u',*stage['argv']]
                receipt=json.loads(subprocess.run(command,check=True,capture_output=True,text=True).stdout)
                entry.update(run_id=receipt['run']['id'],status='running');atomic_json(state_path,state)
                subprocess.run([sys.executable,str(HELPER),'annotate','--id',entry['run_id'],
                    '--project','AsymVPR','--tags','salad-matched-20261209'],check=True,capture_output=True)
                print(stage['key'],entry['run_id'],flush=True)
            last=None
            while True:
                if STOP:
                    subprocess.run([sys.executable,str(HELPER),'stop','--id',entry['run_id']],check=True,capture_output=True)
                    state['status']='stopped';atomic_json(state_path,state);raise SystemExit(130)
                with urllib.request.urlopen('http://127.0.0.1:8765/api/run?id='+entry['run_id'],timeout=20) as response:
                    child=json.load(response)
                if child.get('latest') and child['latest']!=last:
                    logger.log(index,**{'active/'+k.replace('/','_'):v for k,v in child['latest'].items() if isinstance(v,(int,float))})
                    last=child['latest']
                if child['status']=='completed':
                    verify_stage_result(stage)
                    entry['status']='complete';atomic_json(state_path,state);summarize(root)
                    logger.log(index+1,**{'queue/completed_stages':index+1});break
                if child['status'] in ('failed','stopped'):
                    state['status']=entry['status']=child['status'];atomic_json(state_path,state)
                    raise RuntimeError(f'{stage["key"]} {child["status"]}; inspect {entry["run_id"]}')
                time.sleep(10)
        state.update(status='completed',current_stage=None);atomic_json(state_path,state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','bank','queue','report'])
    parser.add_argument('--config',default='configs/salad_matched.json')
    parser.add_argument('--root',default='runs/salad_matched_20261209')
    args=parser.parse_args()
    if args.stage=='prepare':prepared(args.config)
    elif args.stage=='bank':prepare_bank(args.root)
    elif args.stage=='queue':queue(args.root)
    else:summarize(args.root)


if __name__=='__main__':main()
