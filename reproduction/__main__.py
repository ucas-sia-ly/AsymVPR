"""Small, stdlib-only entry point for the generation → teacher → student project."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from reproduction.project import ROOT, inspect, read_json


TRAINROOM = Path("/home/admin123/.codex/skills/local-training-terminal/scripts/trainroom.py")
MODULES = {"teacher": "train_dino_gsv_mixed", "student": "night_train",
           "baseline": "run", "evaluate": "evaluate"}
LABELS = {"teacher": "BoQ教师训练", "student": "轻量学生夜间蒸馏",
          "baseline": "轻量学生白天蒸馏", "evaluate": "固定权重评测"}


def parser():
    p = argparse.ArgumentParser(prog="python -m reproduction",
        description="AsymVPR：夜景生成数据、教师训练与轻量学生蒸馏。")
    commands = p.add_subparsers(dest="command")
    check = commands.add_parser("inspect", help="只读查看协议、路径、冻结数据与已有结果")
    check.add_argument("--config", help="可选：检查指定JSON配置")
    for name, module in MODULES.items():
        example = {
            "teacher": "teacher --config configs/teacher.json --ratio real --preflight",
            "student": "student --config configs/boq_b2_gsv_night_final.json --stage snapshot",
            "baseline": "baseline --config configs/boq_b2.json --stage manifest",
            "evaluate": "evaluate --config configs/boq_b2.json --manifest-only",
        }[name]
        child = commands.add_parser(name, help=LABELS[name],
            description=f"{LABELS[name]}；底层入口 reproduction.{module}。默认只打印计划。",
            epilog=f"计划示例：python -m reproduction {example}。其他参数原样转发。"
                   "--execute 才通过Trainroom执行；训练必须使用新输出目录。")
        child.add_argument("--config", required=True, help="显式提供本次配置；新实验使用新的输出目录")
        child.add_argument("--execute", action="store_true", help="通过Trainroom提交计划")
        if name != "evaluate":
            child.add_argument("--resume", action="store_true",
                               help="允许接续同一配置的已有输出；底层仍严格校验身份和完整状态")
        child.add_argument("--python", default=os.environ.get("ASYMVPR_PYTHON", sys.executable),
                           help="训练环境解释器，默认当前Python或ASYMVPR_PYTHON")
        if name == "teacher":
            child.add_argument("--ratio", choices=("real", "8:1", "4:1"), required=True,
                               help="真实:生成；real表示仅真实图")
        elif name in ("student", "baseline"):
            stages = ("all", "snapshot", "prepare", "train") if name == "student" else ("all", "manifest", "prepare", "train")
            child.add_argument("--stage", choices=stages, default="all")
    return p


def plan(args, extra):
    config_path = Path(args.config).expanduser().resolve()
    config = read_json(config_path)
    if not isinstance(config, dict):
        raise ValueError(f"找不到JSON配置：{config_path}")
    # These options control the checked output and must not be overridden after `--`.
    if extra[:1] == ["--"]:
        extra = extra[1:]
    if any(arg.split("=", 1)[0] in {"--config", "--ratio", "--stage"} for arg in extra):
        raise ValueError("--config、--ratio、--stage 必须放在转发分隔符 -- 之前")
    options = ["--config", str(config_path)]
    if args.command == "teacher":
        output = Path(config["root"]) / args.ratio.replace(":", "to")
        options += ["--ratio", args.ratio]
    elif args.command in ("student", "baseline"):
        output = Path(config["output_dir"])
        options += ["--stage", args.stage]
    else:
        output = None
    if output is not None and not output.is_absolute():
        output = ROOT / output
    resolved = shutil.which(args.python)
    interpreter = str(Path(resolved or args.python).expanduser().resolve())
    if not Path(interpreter).is_file():
        raise ValueError(f'找不到Python解释器：{args.python}')
    if args.command == "teacher":
        threads = str(config.get("cpu_threads", 6))
        command = ["/usr/bin/env", f"OMP_NUM_THREADS={threads}", "OPENBLAS_NUM_THREADS=1",
                   f"MKL_NUM_THREADS={threads}", "/usr/bin/systemd-run", "--user", "--scope", "--quiet",
                   f"--unit=asym-teacher-{os.getpid()}", "-p", "MemoryHigh=10G", "-p", "MemoryMax=13G",
                   "-p", "MemorySwapMax=0", interpreter, "-u", "-m", "reproduction.train_dino_gsv_mixed"]
    else:
        script = {"student": "night_launch.sh", "baseline": "launch.sh", "evaluate": "eval_launch.sh"}[args.command]
        command = ["/usr/bin/env", f"ASYMVPR_PYTHON={interpreter}", "/bin/bash", str(ROOT / "reproduction" / script)]
    command += options + extra
    name = f"AsymVPR · {LABELS[args.command]} · {config_path.stem}"
    if args.command == "teacher":
        name += f" · 真实:生成={args.ratio}"
    elif args.command in ("student", "baseline"):
        name += f" · {args.stage}"
    launch = [sys.executable, str(TRAINROOM), "launch", "--cwd", str(ROOT), "--name", name[:100], "--", *command]
    return {"command": args.command, "config": str(config_path),
            "output": str(output) if output is not None else None,
            "existing_output": output.exists() if output is not None else None,
            "descriptor_dim": config.get("descriptor_dim"), "trainroom_command": shlex.join(launch)}, launch, output


def main(argv=None):
    p = parser()
    args, extra = p.parse_known_args(argv)
    if args.command is None:
        p.print_help()
        return 0
    try:
        if args.command == "inspect":
            if extra:
                p.error("inspect 不接受转发参数")
            result = inspect(args.config)
        else:
            result, launch, output = plan(args, extra)
            if args.execute:
                if (output is not None and output.exists() and not getattr(args, 'resume', False)
                        and (not output.is_dir() or any(output.iterdir()))):
                    raise ValueError(f"输出目录已有内容，请在新配置中指定新目录：{output}")
                if not TRAINROOM.is_file():
                    raise ValueError(f"找不到Trainroom助手：{TRAINROOM}")
                return subprocess.run(launch, cwd=ROOT, check=False).returncode
            result["mode"] = "plan_only"
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
