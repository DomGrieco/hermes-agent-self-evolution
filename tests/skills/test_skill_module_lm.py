"""Tests for SkillModule construction."""

from evolution.skills.skill_module import SkillModule


def test_skill_module_constructs_with_skill_text_only():
    module = SkillModule("# Skill body")
    assert module.skill_text == "# Skill body"
    assert hasattr(module, "predictor")
