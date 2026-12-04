"""CPU checks for teacher identity, independent spaces and matched budgets."""
import json
from pathlib import Path
import pytest
from reproduction import ratio_teacher_students as study


@pytest.fixture
def project(tmp_path, monkeypatch):
    root=tmp_path/'project'
    configs=Path(__file__).resolve().parents[1]/'configs'
    def write(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value))
    for name in ('boq_b2.json','boq_b2_gsv_night_final.json'):
        write(root/'configs'/name,json.loads((configs/name).read_text()))
    write(root/'runs/boq_b2_gsv_night_final/inputs/summary.json',
          dict(total=61984,train=58885,val=3099,manifest_sha256='a'*64))
    write(root/'artifacts/gallery_cache/manifest.json',dict(num_images=529506))
    teachers={}
    for arm in ('1to8','1to1'):
        teacher=root/arm/'final.pt'
        teacher.parent.mkdir(parents=True);teacher.write_bytes(arm.encode())
        write(teacher.parent/'completed.json',dict(epochs=10,steps=4890,final_sha256=study.sha(teacher)))
        teachers[arm]=teacher
    # Pin real code bytes without importing models or touching live experiments.
    actual=Path(__file__).resolve().parents[1]
    for name in ('reproduction','src'):
        (root/name).symlink_to(actual/name,target_is_directory=True)
    monkeypatch.setattr(study,'ROOT',root);monkeypatch.setattr(study,'TEACHERS',teachers)
    return root


def test_new_teachers_use_independent_caches_and_matching_students(project):
    plan=study.prepare(project/'outputs')
    assert [r['arm'] for r in plan['jobs']]==['1to8','1to1']
    paths=[]
    for job in plan['jobs']:
        day=json.loads(Path(job['day_config']).read_text())
        night=json.loads(Path(job['night_config']).read_text())
        assert Path(day['teacher_weights']).name=='final.pt'
        assert day['teacher_weights']==night['teacher_weights']==job['teacher']
        assert night['base_cache']==day['cache_dir']
        assert night['init_checkpoint']==str(Path(day['output_dir'])/'best.pt')
        assert job['day_steps']==124110 and job['night_steps']==18410
        assert day['seed']==night['seed']==2026
        assert day['precision']==night['precision']=='float32'
        paths.append(night['base_cache'])
    assert len(set(paths))==2


def test_teacher_or_configuration_drift_is_not_silently_resumed(project):
    output=project/'outputs';plan=study.prepare(output)
    config=Path(plan['jobs'][0]['night_config'])
    value=json.loads(config.read_text());value['seed']=42
    config.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='Frozen experiment identity changed'):
        study.prepare(output)


def test_uncompleted_or_wrong_teacher_export_rejected(project):
    teacher=study.TEACHERS['1to1'];teacher.write_bytes(b'changed')
    with pytest.raises(ValueError,match='completion receipt'):
        study.prepare(project/'outputs')
