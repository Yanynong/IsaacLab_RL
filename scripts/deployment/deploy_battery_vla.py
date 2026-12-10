#!/usr/bin/env python3
"""Run a local shared-noise overlay against AgiBot weights without editing AgiBot."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--agibot-root", type=Path, default=Path("/home/yyn/AgiBot-World"))
    args, remaining = parser.parse_known_args()
    agibot = args.agibot_root.expanduser().resolve()
    overlay = Path(__file__).resolve().parents[2] / "integrations/agibot"
    manifest = json.loads((overlay / "upstream_manifest.json").read_text())
    for relative, expected in manifest["agibot_sources"].items():
        actual = hashlib.sha256((agibot / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Upstream {relative} changed. Review the overlay before using this version.")
    sys.path.insert(0, str(agibot))
    # Load normal dependency packages first, then replace only the reviewed model module.
    import go1.internvl.model.go1 as model_package

    module_name = "go1.internvl.model.go1.modeling_go1"
    spec = importlib.util.spec_from_file_location(module_name, overlay / "go1/modeling_go1.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    model_package.GO1Model = module.GO1Model
    model_package.modeling_go1 = module
    sys.argv = [str(overlay / "evaluate/deploy.py"), *remaining]
    print(f"[PixelSAC VLA] Using {overlay}; upstream remains {agibot}", flush=True)
    runpy.run_path(str(overlay / "evaluate/deploy.py"), run_name="__main__")


if __name__ == "__main__":
    main()
