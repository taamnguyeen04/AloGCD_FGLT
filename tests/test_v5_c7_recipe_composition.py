"""C7 acceptance: recipes compose --v4-mode with --proto* and match the spec."""

import argparse
import importlib.util
from pathlib import Path
import sys

import torch

TRAIN = Path(__file__).resolve().parents[1] / "v5" / "src" / "prototail_gcd" / "train.py"


def _load():
    spec = importlib.util.spec_from_file_location("v5_train_c7", TRAIN)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


train = _load()

FIELDS = {
    "recipe": "auto",
    "use_momentum_teacher": None,
    "v4_mode": None,
    "backbone_lr_scale": None,
    "ep0_distill_weight": None,
    "ep0_distill_weight_cl": None,
    "proto": "off",
    "proto_ta": False,
    "proto_ca": False,
}


def _args(**overrides):
    values = dict(FIELDS)
    values.update(overrides)
    return argparse.Namespace(**values)


def test_recipes_expand_as_specified():
    cases = {
        "r1": dict(use_momentum_teacher=False),
        "r2": dict(use_momentum_teacher=True),
        "hw": dict(use_momentum_teacher=True, v4_mode="m1_lpft", backbone_lr_scale=1.0),
        "m1": dict(use_momentum_teacher=True, v4_mode="m1_lpft", backbone_lr_scale=0.2),
        "m2": dict(
            use_momentum_teacher=True,
            v4_mode="m2_gated",
            backbone_lr_scale=1.0,
            ep0_distill_weight=1.5,
            ep0_distill_weight_cl=0.05,
        ),
        "c": dict(use_momentum_teacher=False, proto="p0", proto_ta=True),
        "d": dict(use_momentum_teacher=False, proto="p0", proto_ta=True, proto_ca=True),
    }
    for recipe, expected in cases.items():
        args = _args(recipe=recipe)
        train.apply_recipe(args)
        for key, value in expected.items():
            assert getattr(args, key) == value, (
                f"{recipe}.{key} = {getattr(args, key)!r} != {value!r}"
            )


def test_explicit_flag_wins_over_recipe():
    args = _args(recipe="m1", backbone_lr_scale=0.7)
    train.apply_recipe(args)
    assert args.backbone_lr_scale == 0.7
    assert args.v4_mode == "m1_lpft"


def test_hw_alias_is_m1_with_scale_1():
    """HW must be distinguishable from M1 only by bb_lr_scale (spec section 2.6)."""
    hw = _args(recipe="hw")
    m1 = _args(recipe="m1")
    train.apply_recipe(hw)
    train.apply_recipe(m1)
    assert hw.v4_mode == m1.v4_mode == "m1_lpft"
    assert hw.backbone_lr_scale == 1.0
    assert m1.backbone_lr_scale == 0.2
    assert hw.ep0_distill_weight is None and m1.ep0_distill_weight is None


def test_auto_is_noop():
    args = _args(recipe="auto")
    before = dict(vars(args))
    train.apply_recipe(args)
    assert vars(args) == before


def test_recipe_composes_with_proto_in_main_flow():
    """--v4-mode must not clear --proto p0 (the C7 composition requirement)."""
    # v6: the old string check passed while m1/m2 + p0 left method.enabled
    # False. Check the behaviour instead (see tests/test_v6_fix.py too).
    source = TRAIN.read_text(encoding="utf-8")
    assert "Prototype plugin is orthogonal and can be layered on top" in source
    assert "use_parts, method_config[\"enabled\"] = resolve_method_activation(" in source
    assert train.resolve_method_activation(
        v4_active=True, v3_spec=None, proto_on=True, use_parts=True,
        enable_prototail_flag=False, yaml_enabled=False,
    ) == (True, True)
