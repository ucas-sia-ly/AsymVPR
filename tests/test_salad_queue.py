import json

import pytest

from reproduction.benchmarks import sha256
from reproduction.salad_experiment import verify_stage_result


def initial_result(tmp_path):
    student=tmp_path/'student'
    output=student/'initial_evaluation'
    output.mkdir(parents=True)
    weights=student/'best.pt';weights.write_bytes(b'student')
    teacher=tmp_path/'teacher.pt';teacher.write_bytes(b'teacher')
    config=student/'night.json'
    config.write_text(json.dumps({'init_checkpoint':str(weights),'teacher_weights':str(teacher)}))
    marker=output/'summary.json'
    result=dict(checkpoint_sha256=sha256(weights),teacher_sha256=sha256(teacher),
                config_sha256=sha256(config),datasets={'msls':{'metrics_percent':{'R@1':80.,'R@5':90.,'R@10':95.}}})
    marker.write_text(json.dumps(result))
    return {'key':'efficientvit_b2_initial','kind':'evaluation','marker':str(marker)},result,marker


def test_initial_evaluation_accepts_real_dataset_schema_without_fake_status(tmp_path):
    stage,result,_=initial_result(tmp_path)
    assert 'status' not in result
    verify_stage_result(stage)


@pytest.mark.parametrize('damage',['wrong_teacher','incomplete_dataset','bad_recall'])
def test_initial_evaluation_cannot_advance_with_wrong_or_incomplete_result(tmp_path,damage):
    stage,result,marker=initial_result(tmp_path)
    if damage=='wrong_teacher':result['teacher_sha256']='different'
    elif damage=='incomplete_dataset':result['datasets']={}
    else:result['datasets']['msls']['metrics_percent']['R@1']=float('nan')
    marker.write_text(json.dumps(result))
    with pytest.raises(RuntimeError):verify_stage_result(stage)
