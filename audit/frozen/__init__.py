from pathlib import Path
import sys

# v4.2 binds its source bytes and imports v4.1 by its historical package name.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.qwen_curriculum import content_audit_v4 as features, content_audit_v42 as policy
sys.path.pop(0)
