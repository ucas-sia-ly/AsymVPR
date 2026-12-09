"""Isolated real-data SALAD checks. Never writes formal model weights or Recall."""
import argparse
from contextlib import nullcontext
import gc
import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np
from PIL import Image
import torch
from pytorch_metric_learning import losses, miners

from reproduction.asym_model import build_gallery, build_student, asym_loss
from reproduction.benchmarks import sha256
from reproduction.data import transform
from reproduction.evaluate import atomic_json, validate_inference_checkpoint
from reproduction.monitoring import TrainingLogger
from reproduction.night_data import load_records
from reproduction.night_objective import night_objective
from reproduction.night_train import PairedReplay, checkpoint_payload, restore_state
from reproduction.run import configure_cuda, provenance, save_checkpoint, validate_resume_state
from reproduction.salad_experiment import read, source_identity
from reproduction.salad_model import TeacherSALAD
from reproduction.teacher_train import TeacherViews, collate_places, trial_summary


def clear():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)


def cpu_checks(root):
    root=Path(root)
    teacher=read(root/'teacher.json')
    selected=read(teacher['selection_config'])
    data=TeacherViews(teacher)
    counts=trial_summary(data,teacher)
    assert counts['total_steps']==4890 and counts['places']==62514
    assert all(x['generated']==27784 and x['real']==222272 for x in counts['epoch_counts'])
    student=read(root/'efficientvit_b2/night.json')
    train=load_records(student,'train');val=load_records(student,'val');all_rows=load_records(student,'all')
    assert (len(train),len(val),len(all_rows))==(54632,3099,61984)
    assert student['train_selection_sha256']=='4e9ecbc87d215d5d0ee31c7c63774bfb94916951df675ffb2427398bab317279'
    assert sha256(student['train_selection'])==selected['train_selection_sha256']
    meta=read(Path(student['base_cache'])/'manifest.json')
    original=Path(student['snapshot_base_cache'])
    for name in ('manifest.json','paths.npy','labels.npy','offsets.npy','place_keys.json'):
        assert sha256(Path(student['base_cache'])/name)==sha256(original/name)
    for name in ('efficientvit_b2','mobilevitv2'):
        day=read(root/name/'day.json');night=read(root/name/'night.json')
        assert day['teacher_weights']==night['teacher_weights']==teacher['init_checkpoint']
        assert day['descriptor_dim']==night['descriptor_dim']==8448
        assert day['epochs']==15 and night['epochs']==10
        assert math.ceil(meta['num_images']/day['batch_size'])*15==124110
        assert night['night_batch_size']==night['replay_batch_size']==32
        assert night['fixed_night_teacher_weight']==.7 and night['night_loss_weight']==.5
        assert night['replay_loss_enabled'] is True and night['gsv_camera']=='conditional'
        assert night['init_checkpoint']==day['output_dir']+'/best.pt'
    result=dict(status='passed',formal_weights_modified=False,teacher_batch_plan=counts,
                day_images=meta['num_images'],day_places=meta['num_places'],
                filtered_train=len(train),frozen_val=len(val),
                descriptor_dim=8448,teacher_sha256=sha256(student['teacher_weights']))
    atomic_json(root/'checks/input_checks.json',result)
    return result


def teacher_checks(root,logger):
    c=read(root/'teacher.json');seed(c['seed'])
    data=TeacherViews(c)
    batches=list(data.batches(c['seed'],0))
    model=TeacherSALAD(c).cuda().train()
    state=torch.load(c['init_checkpoint'],map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True);del state
    optimizer=torch.optim.AdamW([
        dict(params=model.backbone.parameters(),lr=c['lr'],weight_decay=c['weight_decay']),
        dict(params=model.aggregator.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])])
    criterion=losses.MultiSimilarityLoss(alpha=1,beta=50,base=0.)
    miner=miners.MultiSimilarityMiner(epsilon=.1)
    scaler=torch.amp.GradScaler('cuda')
    observations=[]
    for batch_index in (0,len(batches)-1):
        images,labels,generated=collate_places([data[i] for i in batches[batch_index]],4)
        images=images.flatten(0,1).cuda();labels=labels.flatten().cuda()
        for attempt in range(8):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                descriptors=model(images)
                pairs=miner(descriptors,labels)
                loss=criterion(descriptors,labels,pairs)
            if not torch.isfinite(loss):raise FloatingPointError('Teacher preflight loss is nonfinite')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            finite=all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            scaler.step(optimizer);scaler.update()
            if finite:break
            print('Teacher AMP startup overflow: skipped update, reduced scale',scaler.get_scale(),flush=True)
        else:raise FloatingPointError('Teacher AMP did not reach finite gradients')
        assert all(p.grad is None for block in model.backbone.model.blocks[:-2] for p in block.parameters())
        observations.append(dict(images=len(images),generated=generated,loss=float(loss.detach()),
                                 positive_pairs=pairs[0].numel(),amp_scale=scaler.get_scale()))
        logger.log(len(observations),**{'check/teacher_loss':float(loss.detach()),
                                       'check/teacher_images':len(images),
                                       'check/teacher_peak_gib':torch.cuda.max_memory_allocated()/1024**3})
        del images,labels,descriptors,loss,pairs
    with tempfile.TemporaryDirectory(dir=root/'checks',prefix='teacher-state-') as tmp:
        p=Path(tmp)/'state.pt';torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict()),p)
        restored=torch.load(p,map_location='cpu',weights_only=False)
        model.load_state_dict(restored['model'],strict=True);optimizer.load_state_dict(restored['optimizer'])
        scaler.load_state_dict(restored['scaler']);del restored
    result=dict(status='passed',isolated_optimizer_updates=2,batches=observations,
                checkpoint_optimizer_scaler_roundtrip=True,peak_gib=torch.cuda.max_memory_allocated()/1024**3)
    atomic_json(root/'checks/teacher_gpu.json',result)
    del model,optimizer,scaler,data,batches;clear()
    return result


def pair_inputs(dataset,all_rows,indexes):
    rows=[dataset[i] for i in indexes]
    night=torch.stack([r[0] for r in rows]);day=torch.stack([r[1] for r in rows])
    source=[];clean=[]
    for row in rows:
        original=all_rows[row[2]]
        with Image.open(original['source_path']) as image:source.append(dataset.transform(image.convert('RGB')))
        with Image.open(original['night_path']) as image:clean.append(dataset.transform(image.convert('RGB')))
    return dict(night=night,day=day,source=torch.stack(source),clean=torch.stack(clean),
                places=torch.tensor([r[4] for r in rows],device='cuda'),
                replay=torch.tensor([int(dataset.labels[r[5]]) for r in rows],device='cuda'))


def student_checks(root,name,logger):
    day=read(root/name/'day.json');night=read(root/name/'night.json');seed(2026)
    all_rows=load_records(night,'all');train_rows=load_records(night,'train')
    data=PairedReplay(train_rows,all_rows,night,0)
    full=pair_inputs(data,all_rows,range(32))
    tail=pair_inputs(data,all_rows,range(len(data)-8,len(data)))
    mentor=build_gallery(night).cuda().eval()
    # The forward path is compared independently with the official SALAD model.
    from reproduction.comparison_models import build_model
    official=build_model('salad',dict(source_root='third_party/comparison',dino_source=night['dino_source'],
        methods={'salad':dict(weights=night['teacher_weights'])})).cuda().eval()
    sample=full['source'][:2].cuda()
    with torch.inference_mode():
        ours=mentor(sample);reference=official(sample)
        torch.testing.assert_close(ours,reference,atol=1e-6,rtol=1e-5)
    reference_error=float((ours-reference).abs().max());del official,sample,ours,reference;clear()
    for values in (full,tail):
        for key in ('source','day','clean'):
            with torch.inference_mode():
                values[key+'_teacher']=torch.cat([mentor(x.cuda()) for x in values[key].split(16)]).detach().clone()
    assert all(p.grad is None for p in mentor.parameters())
    del mentor;clear()
    meta=read(Path(day['cache_dir'])/'manifest.json')
    # Full-size memory fixture, populated ONLY from the observed real-day
    # teacher views. Unobserved rows remain zero. Never exported as a bank.
    centers=torch.zeros((meta['num_places'],8448),device='cuda')
    variances=torch.zeros_like(centers)
    labels=torch.cat([x[k] for x in (full,tail) for k in ('places','replay')])
    targets=torch.cat([x[k] for x in (full,tail) for k in ('source_teacher','day_teacher')])
    for label in labels.unique():
        values=targets[labels==label];centers[label]=values.mean(0)
        if len(values)>1:variances[label]=values.var(0,unbiased=True)
    model=build_student(day,pretrained=True).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=day['lr'],weight_decay=day['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=15,eta_min=day['min_lr'])
    day_images=torch.cat((full['source'],full['day'])).cuda()
    day_targets=torch.cat((full['source_teacher'],full['day_teacher'])).clone()
    day_labels=torch.cat((full['places'],full['replay']))
    diagnostics=[]
    for n in (64,meta['num_images']%64):
        optimizer.zero_grad(set_to_none=True)
        loss=asym_loss(model(day_images[:n]),day_targets[:n],day_labels[:n],centers,variances,
                      day['temperature'],day['gamma'],day['bank_chunk_size'])
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
        optimizer.step();diagnostics.append(dict(stage='day',images=n,loss=float(loss.detach()),grad=float(grad)))
    with tempfile.TemporaryDirectory(dir=root/'checks',prefix=name+'-state-') as tmp:
        p=Path(tmp)/'day.pt';identity=provenance(day,meta)
        save_checkpoint(p,model,optimizer,scheduler,0,2,2,-1.,day,identity)
        saved=torch.load(p,map_location='cpu',weights_only=False);validate_resume_state(saved,day,identity,meta)
        validate_inference_checkpoint(dict(model=saved['model'],config=day,provenance=identity),night,sha256(day['teacher_weights']))
        del saved
        optimizer=torch.optim.AdamW([dict(params=model.backbone.parameters(),lr=night['lr_backbone']),
            dict(params=model.aggregator.parameters(),lr=night['lr_aggregator'])],weight_decay=night['weight_decay'])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=10,eta_min=0.)
        lineage={'isolated_preflight_only':True}
        def update(values):
            optimizer.zero_grad(set_to_none=True)
            q=model(torch.cat((values['night'],values['day'])).cuda());n=len(values['night'])
            loss,metrics=night_objective(q[:n],q[n:],teacher_night=values['clean_teacher'],
                teacher_source_day=values['source_teacher'],teacher_replay_day=values['day_teacher'],
                night_place_ids=values['places'],replay_place_ids=values['replay'],centroids=centers,
                variances=variances,temperature=night['temperature'],gamma=night['gamma'],chunk_size=night['bank_chunk_size'])
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            assert torch.isfinite(loss) and float(grad)>0
            optimizer.step();return float(loss.detach()),float(grad),metrics
        loss,grad,metrics=update(full)
        diagnostics.append(dict(stage='night',images=64,loss=loss,grad=grad))
        p=Path(tmp)/'night.pt'
        torch.save(checkpoint_payload(model,optimizer,scheduler,0,1,1,{'score':0.},{},night,lineage),p)
        expected,grad,metrics=update(tail)
        diagnostics.append(dict(stage='night_tail',images=16,loss=expected,grad=grad))
        saved=torch.load(p,map_location='cpu',weights_only=False)
        restore_state(saved,model,optimizer,scheduler,night,lineage,1708)
        actual,grad,metrics=update(tail)
        assert abs(actual-expected)<=max(1e-4,abs(expected)*1e-5),(actual,expected)
        del saved
    result=dict(status='passed',student=name,descriptor_dim=8448,real_data=True,
                isolated_optimizer_updates=5,bank_shape=list(centers.shape),
                bank_values='isolated memory fixture; observed day-view statistics, unobserved rows zero; never reused',
                teacher_max_abs_error_against_official=reference_error,day_and_night_checkpoint_restore=True,
                stochastic_tail_loss_before_restore=expected,stochastic_tail_loss_after_restore=actual,
                updates=diagnostics,peak_gib=torch.cuda.max_memory_allocated()/1024**3,
                formal_weights_modified=False,recall_reported=False)
    atomic_json(root/f'checks/{name}_gpu.json',result)
    logger.log(3 if name=='efficientvit_b2' else 4,**{'check/student_peak_gib':result['peak_gib'],
                                                   'check/student_tail_loss':actual})
    del model,optimizer,scheduler,centers,variances,full,tail,data,all_rows,train_rows;clear()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/salad_matched_20261209'))
    args=parser.parse_args();root=args.root;root.joinpath('checks').mkdir(exist_ok=True)
    configure_cuda();torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    inputs=cpu_checks(root)
    with TrainingLogger(config={'stage':'isolated_salad_real_data_checks','formal_training':False},total_steps=4) as logger:
        logger.log(0,**{'check/filtered_train':inputs['filtered_train']})
        teacher=teacher_checks(root,logger)
        students=[student_checks(root,n,logger) for n in ('efficientvit_b2','mobilevitv2')]
        # The paused comparison must retain its own frozen implementation.
        import importlib.util
        wrapper=Path('runs/comparison_night_20261209_resume/resume_anyloc_frozen.py')
        from reproduction import comparison_eval
        old=read(wrapper.with_name('config.json'))
        snapshot=wrapper.with_name('source_snapshot_before_salad')
        for name,digest in old['implementation'].items():assert sha256(snapshot/name)==digest
        result=dict(status='passed',source_identity=source_identity(root),input_checks=inputs,
                    teacher_gpu=teacher,student_gpu=students,isolated_optimizer_updates=12,
                    anyloc_frozen_source_verified=True,formal_weights_modified=False,recall_reported=False)
        atomic_json(root/'checks/ready.json',result);logger.log(4,**{'check/all_passed':1})
        print(json.dumps({'status':'passed','optimizer_updates':12,'students':2}),flush=True)


if __name__=='__main__':main()
