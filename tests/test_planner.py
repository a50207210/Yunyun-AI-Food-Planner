"""重要行為測試：數值、限制條件與誠實的失敗處理。"""

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from planner import PlanConfig, calculate_food, generate_plan, load_foods, validate_foods


@pytest.fixture(scope="module")
def foods():
    return load_foods(Path(__file__).resolve().parents[1] / "data" / "foods.csv")


@pytest.fixture(scope="module")
def regular_plan(foods):
    return generate_plan(foods, PlanConfig(budget_twd=1500, daily_kcal=2000, seed=42))


def assert_plan_constraints(plan, foods):
    assert plan["status"] == "feasible", plan["message"]
    assert len(plan["meals"]) == 21
    assert len(plan["days"]) == 7
    actual_signatures = [tuple(sorted(part["food_id"] for part in meal["components"])) for meal in plan["meals"]]
    assert len(set(actual_signatures)) == 21
    total_cost = 0.0
    rows = foods.set_index("food_id")
    for day in range(1, 8):
        day_meals = [meal for meal in plan["meals"] if meal["day"] == day]
        assert {meal["meal"] for meal in day_meals} == {"breakfast", "lunch", "dinner"}
        kcal = 0.0
        found_fruit = False
        for meal in day_meals:
            groups = [part["food_group"] for part in meal["components"]]
            assert "grain" in groups and "protein" in groups
            if meal["meal"] == "breakfast":
                assert "drink" in groups or "dairy" in groups
            else:
                assert "veg" in groups
            found_fruit |= "fruit" in groups
            for part in meal["components"]:
                source = rows.loc[part["food_id"]]
                assert plan["config"]["diet"] in source["diet_tags"].split("|")
                assert part["food_id"] not in plan["config"]["excluded_ids"]
                assert not set(str(source["allergens"]).split("|")) & set(plan["config"]["allergens"])
                expected_kcal = source["kcal"] * part["grams"] / source["serving_g"]
                assert math.isclose(part["kcal"], expected_kcal, abs_tol=1e-5)
                kcal += part["kcal"]
                total_cost += source["price_twd"] * part["grams"] / source["serving_g"]
                if part["food_group"] == "grain":
                    assert part["grams"] <= (300 if meal["meal"] == "breakfast" else 350) + 1e-6
        assert found_fruit
        target = plan["config"]["daily_kcal"]
        tolerance = plan["config"]["tolerance"]
        assert target * (1 - tolerance) - 1e-5 <= kcal <= target * (1 + tolerance) + 1e-5
    assert total_cost <= plan["config"]["budget_twd"] + 1e-5
    assert math.isclose(total_cost, plan["summary"]["total_cost_twd"], abs_tol=0.011)
    json.dumps(plan, allow_nan=False, ensure_ascii=False)


def test_complete_week_is_computed_from_source_rows(regular_plan, foods):
    assert_plan_constraints(regular_plan, foods)
    assert regular_plan["summary"]["unique_meal_count"] == 21


def test_1200_budget_is_never_silently_exceeded(foods):
    plan = generate_plan(foods, PlanConfig(budget_twd=1200, daily_kcal=2000, seed=64))
    if plan["status"] == "feasible":
        assert_plan_constraints(plan, foods)
    else:
        assert plan["meals"] == []
        assert plan["reason_code"] in {"candidate_search_no_solution", "insufficient_candidates"}
        assert "未" in plan["message"]


def test_vegan_and_excluded_foods_are_hard_constraints(foods):
    excluded = foods[foods["food_group"] == "grain"]["food_id"].iloc[0]
    plan = generate_plan(foods, PlanConfig(budget_twd=2000, daily_kcal=2000, diet="vegan", excluded_ids=[excluded], seed=51))
    assert_plan_constraints(plan, foods)


def test_milk_and_egg_allergens_are_excluded(foods):
    plan = generate_plan(foods, PlanConfig(budget_twd=2000, daily_kcal=2000, allergens=["milk", "egg"], seed=37))
    assert_plan_constraints(plan, foods)


def test_seed_changes_menu(regular_plan, foods):
    changed = generate_plan(foods, PlanConfig(budget_twd=1500, daily_kcal=2000, seed=43))
    assert_plan_constraints(changed, foods)
    assert [meal["signature"] for meal in regular_plan["meals"]] != [meal["signature"] for meal in changed["meals"]]


def test_seed_reproduces_menu(regular_plan, foods):
    repeated = generate_plan(foods, PlanConfig(budget_twd=1500, daily_kcal=2000, seed=42))
    assert repeated["meals"] == regular_plan["meals"]


def test_unrealistically_low_budget_has_no_false_success(foods):
    plan = generate_plan(foods, PlanConfig(budget_twd=1, daily_kcal=2000))
    assert plan["status"] == "no_solution"
    assert plan["meals"] == []
    assert "所有可能組合" in plan["message"]


def test_empty_protein_category_is_explained(foods):
    protein_ids = foods.loc[foods["food_group"] == "protein", "food_id"].tolist()
    plan = generate_plan(foods, PlanConfig(excluded_ids=protein_ids))
    assert plan["status"] == "no_solution"
    assert plan["reason_code"] == "missing_food_group"
    assert "蛋白質來源" in plan["message"]


def test_20g_food_calculation_and_percentage(foods):
    # 手動使用資料列的每份重量核算20g，不依模型估算食物重量或數值。
    row = foods[foods["food_group"] == "protein"].iloc[0]
    result = calculate_food(foods, row["food_id"], 20, target_kcal=2000)
    assert result["ok"]
    factor = 20 / row["serving_g"]
    for nutrient in ("kcal", "protein_g", "fat_g", "carb_g"):
        assert result[nutrient] == pytest.approx(row[nutrient] * factor, abs=1e-5)
    assert result["kcal_percent"] == pytest.approx(row["kcal"] * factor / 2000 * 100, abs=1e-5)
    assert result["source_url"] == row["source_url"]
    assert result["nutrition_basis"] == row["nutrition_basis"]
    assert result["fiber_g"] is None and result["sodium_mg"] is None
    json.dumps(result, allow_nan=False)


def test_food_name_without_estimate_suffix_is_accepted(foods):
    row = foods[foods["food_group"] == "grain"].iloc[0]
    bare = row["name"].replace("(代換估算)", "")
    result = calculate_food(foods, bare, 100)
    assert result["ok"] and result["food_id"] == row["food_id"]


def test_partial_food_name_is_not_silently_guessed(foods):
    result = calculate_food(foods, "雞", 20)
    assert not result["ok"]
    assert "kcal" not in result
    assert result["candidates"]


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_invalid_weight_is_rejected(foods, value):
    result = calculate_food(foods, foods.iloc[0]["food_id"], value)
    assert not result["ok"] and result["error"] == "invalid_input"


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_budget_is_rejected(foods, value):
    with pytest.raises(ValueError):
        generate_plan(foods, PlanConfig(budget_twd=value))


def test_corrupt_csv_nutrients_are_rejected(foods):
    changed = foods.copy()
    changed.loc[0, "kcal"] = float("nan")
    with pytest.raises(ValueError, match="kcal"):
        validate_foods(changed)
    changed = foods.copy()
    changed.loc[0, "serving_g"] = 0
    with pytest.raises(ValueError, match="serving_g"):
        validate_foods(changed)


def test_unknown_gram_based_nutrients_remain_unknown(foods):
    row = foods.iloc[0]
    result = calculate_food(foods, row["food_id"], row["serving_g"])
    assert result["fiber_g"] is None
    assert result["sodium_mg"] is None


def test_invalid_excluded_id_does_not_silently_fail(foods):
    with pytest.raises(ValueError, match="food_id"):
        generate_plan(foods, PlanConfig(excluded_ids=["NOT_A_FOOD_ID"]))
