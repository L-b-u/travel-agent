"""无 pytest 环境下的测试执行器。

用途：本机尚未安装项目依赖（pytest 等）时，用一个纯标准库的实现跑
``tests/test_plan.py`` 与 ``tests/test_verifier.py`` 里的用例，
确认新增模块逻辑正确。

用法：
    python scripts/run_tests_no_pytest.py

装好依赖后请改用：``pytest tests/test_plan.py tests/test_verifier.py -q``
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGETS = ["tests/test_plan.py", "tests/test_verifier.py"]


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def collect(module):
    """收集测试函数：模块级 test_* + 类内 Test* 的 test_* 方法。"""
    cases = []
    for name, obj in inspect.getmembers(module):
        if inspect.isfunction(obj) and name.startswith("test_"):
            cases.append((f"{module.__name__}::{name}", obj))
        elif inspect.isclass(obj) and name.startswith("Test"):
            instance = obj()
            for method_name, method in inspect.getmembers(instance, inspect.ismethod):
                if method_name.startswith("test_"):
                    cases.append((f"{module.__name__}::{name}::{method_name}", method))
    return cases


def main() -> int:
    cases = []
    for rel in TARGETS:
        cases.extend(collect(load_module(ROOT / rel)))

    passed, failed = 0, []
    for label, fn in cases:
        try:
            fn()
            passed += 1
        except Exception as exc:  # noqa: BLE001
            failed.append((label, exc, traceback.format_exc()))

    print(f"{'=' * 68}\n通过 {passed} 个，失败 {len(failed)} 个，共 {len(cases)} 个\n{'=' * 68}")
    for label, exc, tb in failed:
        print(f"❌ {label}\n   {type(exc).__name__}: {exc}")
    if failed:
        print("\n---- 第一个失败的完整堆栈 ----")
        print(failed[0][2])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
