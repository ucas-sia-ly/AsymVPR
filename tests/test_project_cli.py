"""CLI checks use JSON fixtures, never models, services or training jobs."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from reproduction import __main__ as cli
from reproduction import project


def config(tmp_path, **values):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(values))
    return str(path)


@pytest.mark.parametrize("command", [[], ["teacher"], ["student"], ["baseline"], ["evaluate"]])
def test_help_never_imports_ml_libraries(command):
    code = ("import sys; from reproduction.__main__ import main; "
            f"sys.argv=['reproduction',*{command!r},'--help']; "
            "\ntry: main()\nexcept SystemExit as e: assert e.code == 0\n"
            "assert not {'torch','lightning','numpy','timm'} & sys.modules.keys()")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_default_plan_has_no_side_effects(tmp_path, monkeypatch, capsys):
    output = tmp_path / "new run"
    path = config(tmp_path, root=str(output), descriptor_dim=8192)
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("must not launch"))
    assert cli.main(["teacher", "--config", path, "--ratio", "8:1", "--preflight"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "plan_only"
    assert result["output"] == str(output / "8to1")
    assert "MemorySwapMax=0" in result["trainroom_command"]
    assert "--preflight" in result["trainroom_command"]
    assert not output.exists()


def test_execute_rejects_existing_output_before_contacting_trainroom(tmp_path, monkeypatch):
    output = tmp_path / "history"
    output.mkdir()
    (output / "config.json").write_text("{}")
    path = config(tmp_path, output_dir=str(output))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(SystemExit) as error:
        cli.main(["student", "--config", path, "--execute"])
    assert error.value.code == 2
    assert (output / "config.json").read_text() == "{}"


def test_execute_passes_an_argument_list_to_trainroom(tmp_path, monkeypatch):
    path = config(tmp_path, output_dir=str(tmp_path / "new output; literal"))
    helper = tmp_path / "trainroom.py"
    helper.touch()
    monkeypatch.setattr(cli, "TRAINROOM", helper)
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **kwargs:
                        calls.append((command, kwargs)) or subprocess.CompletedProcess(command, 0))
    assert cli.main(["baseline", "--config", path, "--execute"]) == 0
    command, kwargs = calls[0]
    assert isinstance(command, list) and "launch" in command
    assert command[-2:] == ["--stage", "all"]
    assert "shell" not in kwargs
    assert str(helper) in command


def test_forwarded_config_cannot_bypass_output_check(tmp_path):
    path = config(tmp_path, output_dir=str(tmp_path / "new"))
    with pytest.raises(SystemExit):
        cli.main(["student", "--config", path, "--", "--config", "foreign.json"])


def test_inspect_reports_missing_paths_without_creating_them(tmp_path, monkeypatch):
    monkeypatch.setattr(project, "ROOT", tmp_path)
    missing = tmp_path / "missing_cache"
    path = config(tmp_path, descriptor_dim=8192, proj_channels=512, base_cache=str(missing))
    report = project.inspect(path)
    assert report["configs"][0]["paths"]["base_cache"]["exists"] is False
    assert report["protocols"]["teacher_official"]["descriptor_dim"] == 8192
    assert report["protocols"]["student_historical"]["descriptor_dim"] == 12288
    assert report["frozen_generation"] is None
    assert report["student_snapshot"] is None
    assert report["results"] == []
    assert not missing.exists()


def test_resume_allows_backend_to_validate_its_existing_state(tmp_path, monkeypatch):
    output = tmp_path / 'prepared'
    output.mkdir()
    (output / 'config.json').write_text('{}')
    path = config(tmp_path, output_dir=str(output))
    helper = tmp_path / 'trainroom.py'
    helper.touch()
    monkeypatch.setattr(cli, 'TRAINROOM', helper)
    calls = []
    monkeypatch.setattr(cli.subprocess, 'run', lambda command, **kwargs:
                        calls.append(command) or subprocess.CompletedProcess(command, 0))
    assert cli.main(['baseline', '--config', path, '--resume', '--execute']) == 0
    assert len(calls) == 1
    assert '--resume' not in calls[0]  # The backend resumes automatically after identity validation.


def test_python_command_name_resolves_from_path(tmp_path):
    path = config(tmp_path, root=str(tmp_path / 'teacher'))
    args, extra = cli.parser().parse_known_args(['teacher', '--config', path,
                                               '--ratio', 'real', '--python', 'python'])
    _, command, _ = cli.plan(args, extra)
    assert str((cli.ROOT / 'python').resolve()) not in command
    assert str(Path(cli.shutil.which('python')).resolve()) in command


def test_teacher_inspection_does_not_inherit_student_model_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(project, 'ROOT', tmp_path)
    base = tmp_path / 'student.json'
    base.write_text(json.dumps(dict(gsv_root='gsv', teacher_weights='old_teacher',
                                   init_checkpoint='old_student', output_dir='old_run')))
    path = config(tmp_path, base_config=str(base), descriptor_dim=8192, root='new_teacher')
    entry = project.inspect(path)['configs'][0]
    assert 'gsv_root' in entry['paths']
    assert not {'teacher_weights', 'init_checkpoint', 'output_dir'} & entry['paths'].keys()
