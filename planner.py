"""洋洋AI智慧飲食規劃師：可重現、可核對的餐點與預算計算。

本模組不呼叫大型語言模型。random負責組合候選餐點，SciPy MILP負責
從候選的整日菜單選取7天；所有輸出再用同一份食物資料重新檢核。
營養代換估值與教學價格的性質會保留在每一筆輸出中。

限制：候選集合是有限隨機搜尋；找不到結果不等於所有可能組合都無解。
熱量符合目標也不代表微量營養素、鈣、鈉或疾病飲食需求已經足夠。
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


MEAL_LABELS = {"breakfast": "早餐", "lunch": "午餐", "dinner": "晚餐"}
DIETS = {"omnivore", "lacto_ovo", "vegan"}
STANDARD_ALLERGENS = {"soy", "egg", "milk", "wheat", "peanut", "fish", "sesame", "shellfish", "tree_nut", "nuts", "gluten"}
FOOD_GROUPS = {"grain", "protein", "veg", "fruit", "dairy", "drink", "fat"}
NUTRIENTS = ("kcal", "protein_g", "fat_g", "carb_g")
TOTAL_FIELDS = (*NUTRIENTS, "cost_twd")
REQUIRED_COLUMNS = (
    "food_id", "name", "food_group", "meal_slots", "serving_g", "serving_label",
    "kcal", "protein_g", "fat_g", "carb_g", "fiber_g", "sodium_mg", "price_twd",
    "diet_tags", "allergens", "source_title", "source_url", "nutrition_basis", "price_basis",
)
NUMERIC_COLUMNS = ("serving_g", *NUTRIENTS, "price_twd")
NUTRITION_NOTE = (
    "營養數值依CSV列出的資料來源與份量換算；本附檔主要採政府食物代換估值，"
    "並非逐項食物的實測營養成分。未提供的纖維與鈉為未知，不當作0。"
    "熱量達標不代表所有營養素都足夠。"
)
PRICE_NOTE = "花費是可修改的教學估價，按自備／自煮食材用量線性換算，不是店家售價或整包採買金額。"


@dataclass
class PlanConfig:
    budget_twd: float = 1500.0
    daily_kcal: float = 2000.0
    diet: str = "omnivore"
    excluded_ids: list[str] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)
    seed: int = 42
    tolerance: float = 0.10


def _tokens(value: Any) -> set[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return set()
    return {item.strip() for item in str(value).split("|") if item.strip()}


def _finite_number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label}須為數值。")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}須為有效數值。") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        suffix = "大於0的有限數值" if positive else "有限數值"
        raise ValueError(f"{label}須為{suffix}。")
    return number


def validate_foods(foods: pd.DataFrame) -> pd.DataFrame:
    """驗證並複製資料；未知的非必要營養素以NaN保存，輸出時轉為None。"""
    if not isinstance(foods, pd.DataFrame):
        raise ValueError("食物資料必須是pandas DataFrame。")
    missing = sorted(set(REQUIRED_COLUMNS) - set(foods.columns))
    if missing:
        raise ValueError("CSV缺少必要欄位：" + ", ".join(missing))
    if foods.empty:
        raise ValueError("CSV沒有任何食物資料。")
    result = foods.copy(deep=True)
    for column in REQUIRED_COLUMNS:
        if column not in (*NUMERIC_COLUMNS, "fiber_g", "sodium_mg"):
            result[column] = result[column].fillna("").astype(str).str.strip()
    if (result["food_id"] == "").any() or result["food_id"].duplicated().any():
        raise ValueError("food_id不可空白或重複。")
    if (result["name"] == "").any():
        raise ValueError("食物名稱不可空白。")
    if not result["food_group"].isin(FOOD_GROUPS).all():
        raise ValueError("food_group包含不支援的分類。")
    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        values = result[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{column}必須是有限的非負數，不可缺漏。")
    if (result["serving_g"] <= 0).any():
        raise ValueError("每份重量serving_g必須大於0。")
    for column in ("fiber_g", "sodium_mg"):
        raw = result[column]
        blank = raw.isna() | raw.astype(str).str.strip().eq("")
        converted = pd.to_numeric(raw, errors="coerce")
        invalid = (~blank & converted.isna()) | (converted < 0) | np.isinf(converted)
        if invalid.any():
            raise ValueError(f"{column}只能是非負有限數值，或空白表示未知。")
        result[column] = converted
    for row in result.itertuples(index=False):
        slots, diets = _tokens(row.meal_slots), _tokens(row.diet_tags)
        if not slots or not slots <= set(MEAL_LABELS):
            raise ValueError(f"{row.food_id}的meal_slots不正確。")
        if not diets or not diets <= DIETS:
            raise ValueError(f"{row.food_id}的diet_tags不正確。")
        if row.food_group == "grain" and row.kcal <= 0:
            raise ValueError(f"{row.food_id}的主食熱量必須大於0。")
    return result.reset_index(drop=True)


def load_foods(path: str | Path) -> pd.DataFrame:
    """讀取UTF-8或UTF-8 BOM CSV，並執行所有欄位驗證。"""
    return validate_foods(pd.read_csv(Path(path), encoding="utf-8-sig", dtype={"food_id": str}))


def _validate_config(config: PlanConfig) -> PlanConfig:
    if not isinstance(config, PlanConfig):
        raise ValueError("config須使用PlanConfig。")
    budget = _finite_number(config.budget_twd, "每週預算", positive=True)
    kcal = _finite_number(config.daily_kcal, "每日目標熱量", positive=True)
    tolerance = _finite_number(config.tolerance, "熱量容許誤差", positive=True)
    if tolerance > 0.25:
        raise ValueError("此教學版本的熱量容許誤差上限為25%。")
    if config.diet not in DIETS:
        raise ValueError("飲食偏好須為omnivore、lacto_ovo或vegan。")
    if isinstance(config.seed, bool) or not isinstance(config.seed, (int, np.integer)):
        raise ValueError("隨機種子seed須為整數。")
    for items, label in ((config.excluded_ids, "排除食物"), (config.allergens, "排除過敏原")):
        if not isinstance(items, (list, tuple, set)) or any(not isinstance(item, str) for item in items):
            raise ValueError(f"{label}須為字串清單。")
    return PlanConfig(budget, kcal, config.diet, list(config.excluded_ids), list(config.allergens), int(config.seed), tolerance)


def _quantity_note(row: dict[str, Any]) -> str:
    label = str(row["serving_label"])
    if "mL" in label or "ml" in label or "毫升" in label:
        return "液體依資料表以1g約1mL換算，為近似值；請依產品標示修正。"
    if "生" in label or "原料" in label:
        return "此處為可食原料重量；烹煮後重量與外食整份重量不同。"
    if "乾" in label:
        return "此處為乾重；沖泡或烹煮後重量不同。"
    return "重量依資料表serving_label的生重／熟重／乾重基準換算。"


def _component(row: dict[str, Any], servings: float) -> dict[str, Any]:
    result = {
        "food_id": str(row["food_id"]),
        "name": str(row["name"]),
        "food_group": str(row["food_group"]),
        "servings": float(servings),
        "serving_g": float(row["serving_g"]),
        "grams": round(float(row["serving_g"]) * servings, 6),
        "serving_label": str(row["serving_label"]),
        "source_title": str(row["source_title"]),
        "source_url": str(row["source_url"]),
        "nutrition_basis": str(row["nutrition_basis"]),
        "price_basis": str(row["price_basis"]),
        "quantity_note": _quantity_note(row),
    }
    for field_name in NUTRIENTS:
        result[field_name] = round(float(row[field_name]) * servings, 6)
    for field_name in ("fiber_g", "sodium_mg"):
        value = row[field_name]
        result[field_name] = None if pd.isna(value) else round(float(value) * servings, 6)
    result["cost_twd"] = round(float(row["price_twd"]) * servings, 6)
    return result


def _totals(items: list[dict[str, Any]]) -> dict[str, float]:
    return {key: round(math.fsum(float(item[key]) for item in items), 6) for key in TOTAL_FIELDS}


def _normal_name(value: str) -> str:
    """移除明確的資料註記；不做同義詞或烹調方式猜測。"""
    value = value.strip()
    for suffix in ("(代換估算)", "(代換估計)", "(教學近似)", "（代換估算）", "（代換估計）"):
        if value.endswith(suffix):
            value = value[: -len(suffix)].strip()
    return value


def calculate_food(
    foods: pd.DataFrame, food_query: str, grams: float, target_kcal: float = 2000.0
) -> dict[str, Any]:
    """精確食物查找與重量換算；錯誤也以可JSON序列化dict回傳。"""
    try:
        grams = _finite_number(grams, "食物重量", positive=True)
        target_kcal = _finite_number(target_kcal, "每日目標熱量", positive=True)
        if not isinstance(food_query, str) or not food_query.strip():
            raise ValueError("請指定食物名稱或food_id。")
        checked = validate_foods(foods)
    except ValueError as exc:
        return {"ok": False, "error": "invalid_input", "message": str(exc), "candidates": []}
    query = food_query.strip()
    matches = checked[checked["food_id"] == query]
    if matches.empty:
        normal = _normal_name(query)
        matches = checked[checked["name"].map(_normal_name) == normal]
    if len(matches) != 1:
        normal = _normal_name(query)
        candidates = checked[checked["name"].map(lambda name: normal in _normal_name(name))]
        suggestions = candidates[["food_id", "name", "serving_label"]].head(12).to_dict("records")
        return {
            "ok": False,
            "error": "ambiguous_food" if len(matches) > 1 else "food_not_found",
            "message": "請從食物資料表選擇確切名稱或food_id；不依模糊名稱猜測食物。",
            "candidates": suggestions,
        }
    row = matches.iloc[0].to_dict()
    servings = grams / float(row["serving_g"])
    calculated = _component(row, servings)
    return {
        "ok": True, **calculated, "target_kcal": target_kcal,
        "kcal_percent": round(calculated["kcal"] / target_kcal * 100.0, 6),
        "nutrition_note": NUTRITION_NOTE, "price_note": PRICE_NOTE,
    }


def _no_solution(config: PlanConfig, reason: str, message: str, **metadata: Any) -> dict[str, Any]:
    return {
        "config": asdict(config), "status": "no_solution", "reason_code": reason,
        "message": message, "meals": [], "days": [], "summary": {},
        "metadata": {"nutrition_note": NUTRITION_NOTE, "price_note": PRICE_NOTE, **metadata},
    }


def _food_pools(foods: pd.DataFrame, config: PlanConfig) -> dict[str, dict[str, list[dict[str, Any]]]]:
    excluded = set(config.excluded_ids)
    allowed_ids = set(foods["food_id"])
    unknown_ids = excluded - allowed_ids
    if unknown_ids:
        raise ValueError("不認得的排除food_id：" + ", ".join(sorted(unknown_ids)))
    excluded_allergens = set(config.allergens)
    allowed_allergens = STANDARD_ALLERGENS | set().union(*foods["allergens"].map(_tokens))
    if excluded_allergens - allowed_allergens:
        raise ValueError("資料表未定義的過敏原：" + ", ".join(sorted(excluded_allergens - allowed_allergens)))
    records = [
        row for row in foods.to_dict("records")
        if config.diet in _tokens(row["diet_tags"])
        and row["food_id"] not in excluded
        and not (_tokens(row["allergens"]) & excluded_allergens)
    ]
    pools = {}
    for slot in MEAL_LABELS:
        pools[slot] = {group: [] for group in FOOD_GROUPS}
        for row in records:
            if slot in _tokens(row["meal_slots"]):
                pools[slot][row["food_group"]].append(row)
    return pools


def _choose(
    rng: random.Random, options: list[dict[str, Any]], used: set[str], economy: bool = False
) -> dict[str, Any]:
    unused = [row for row in options if row["food_id"] not in used]
    available = unused or options
    if economy:
        weights = []
        for row in available:
            # 保留所有選項，但讓部分候選較常抽到單位熱量／每份較便宜的食物。
            cost = float(row["price_twd"])
            if row["food_group"] in {"grain", "protein"} and row["kcal"] > 0:
                cost *= 70 / float(row["kcal"])
            weights.append(1 / (cost + 2) ** 1.7)
        chosen = rng.choices(available, weights=weights, k=1)[0]
    else:
        chosen = rng.choice(available)
    used.add(chosen["food_id"])
    return chosen


def _beverages(groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    # 優格屬乳品但不是飲品；只有明示液體份量的乳品可作早餐飲品。
    liquid_dairy = [row for row in groups["dairy"] if any(unit in row["serving_label"] for unit in ("mL", "ml", "毫升"))]
    return groups["drink"] + liquid_dairy


def _make_day(
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    config: PlanConfig,
    rng: random.Random,
    economy: bool = False,
) -> dict[str, Any] | None:
    """依各食物群先組合配菜，再把主食調整為0.5代換份的倍數。"""
    used: set[str] = set()
    breakfast_share = rng.uniform(0.25, 0.29)
    lunch_share = rng.uniform(0.35, 0.38)
    targets = [config.daily_kcal * breakfast_share, config.daily_kcal * lunch_share]
    targets.append(config.daily_kcal - sum(targets))
    fruit_slots = [slot for slot in MEAL_LABELS if pools[slot]["fruit"]]
    fruit_slot = rng.choice(fruit_slots)
    # 額外乳品只從真正dairy群選取；豆漿不宣稱等鈣替代。
    dairy_slots = [slot for slot in ("lunch", "dinner") if pools[slot]["dairy"]]
    dairy_slot = rng.choice(dairy_slots) if dairy_slots and rng.random() < 0.60 else None
    meals = []
    for slot_index, slot in enumerate(MEAL_LABELS):
        groups = pools[slot]
        # 前餐因份量上限不足時，把差額分配給後續餐，避免長期只靠容許下限過關。
        remaining_energy = config.daily_kcal - sum(meal["kcal"] for meal in meals)
        remaining_share = sum(targets[slot_index:])
        target = remaining_energy * targets[slot_index] / remaining_share
        grain = _choose(rng, groups["grain"], used, economy)
        protein = _choose(rng, groups["protein"], used, economy)
        lower_energy = config.daily_kcal < 1650
        if slot == "breakfast":
            protein_portions = [1.0, 1.5, 2.0] if lower_energy else [1.5, 2.0, 2.5]
        else:
            protein_portions = [1.5, 2.0, 2.5] if lower_energy else [2.0, 2.5, 3.0]
        protein_portions = [amount for amount in protein_portions if amount * float(protein["serving_g"]) <= 300]
        if not protein_portions:
            return None
        parts = [_component(protein, rng.choice(protein_portions))]
        if slot == "breakfast":
            beverage = _choose(rng, _beverages(groups), used, economy)
            parts.append(_component(beverage, 1.0))
        else:
            vegetable = _choose(rng, groups["veg"], used, economy)
            parts.append(_component(vegetable, rng.choice([1.5, 2.0, 2.5])))
            if groups["fat"]:
                fat = _choose(rng, groups["fat"], used, economy)
                fat_portions = [0.5, 1.0, 1.5] if lower_energy else [1.0, 1.5, 2.0]
                parts.append(_component(fat, rng.choice(fat_portions)))
        if slot == fruit_slot:
            parts.append(_component(_choose(rng, groups["fruit"], used, economy), 1.0))
        if slot == dairy_slot:
            parts.append(_component(_choose(rng, groups["dairy"], used, economy), 1.0))
        remainder = target - sum(component["kcal"] for component in parts)
        # 主食上限相當於最多4.5(早餐)/6(午晚餐)份70kcal代換份。
        # 外部CSV若改為整份食品，依熱量比例換算，避免誤乘6個完整便當。
        max_grain_kcal = 315.0 if slot == "breakfast" else 420.0
        max_grain_grams = 300.0 if slot == "breakfast" else 350.0
        max_servings = max(0.5, math.floor(min(
            max_grain_kcal / float(grain["kcal"]), max_grain_grams / float(grain["serving_g"])
        ) * 2) / 2)
        grain_servings = min(max_servings, max(0.5, round(remainder / float(grain["kcal"]) * 2) / 2))
        parts.insert(0, _component(grain, grain_servings))
        ids = [component["food_id"] for component in parts]
        # 不以份數變更來假裝同一餐是新的組合。
        signature = "|".join(sorted(ids))
        meals.append({
            "meal": slot, "meal_label": MEAL_LABELS[slot], "components": parts,
            "signature": signature, **_totals(parts),
        })
    totals = _totals(meals)
    low = config.daily_kcal * (1 - config.tolerance)
    high = config.daily_kcal * (1 + config.tolerance)
    if not low - 1e-7 <= totals["kcal"] <= high + 1e-7:
        return None
    signatures = [meal["signature"] for meal in meals]
    if len(set(signatures)) != 3:
        return None
    ids = [component["food_id"] for meal in meals for component in meal["components"]]
    return {"meals": meals, **totals, "signatures": signatures, "food_counts": Counter(ids)}


def _select_week(
    candidates: list[dict[str, Any]], config: PlanConfig, food_groups: dict[str, str], rng: random.Random
) -> tuple[list[int] | None, dict[str, Any]]:
    """選出7個整日候選；多樣性是目標，預算與餐點不重複是硬限制。"""
    count = len(candidates)
    all_foods = sorted({food for candidate in candidates for food in candidate["food_counts"]})
    food_index = {food: i for i, food in enumerate(all_foods)}
    nfoods = len(all_foods)
    nvars = count + 2 * nfoods
    objective = np.zeros(nvars)
    # 同一seed產生相同候選與同一個目標式；新seed帶來不同選擇。
    for index, candidate in enumerate(candidates):
        deviation = abs(candidate["kcal"] - config.daily_kcal) / config.daily_kcal
        objective[index] = rng.uniform(0, 1.5) + deviation * 20 + candidate["cost_twd"] * 0.001
    variety_weight = {"grain": 1.0, "protein": 1.3, "veg": 1.1, "fruit": 0.7, "dairy": 0.35, "drink": 0.25, "fat": 0.2}
    for food, offset in food_index.items():
        weight = variety_weight[food_groups[food]]
        objective[count + offset] = -weight
        objective[count + nfoods + offset] = weight * 0.25
    integrality = np.zeros(nvars, dtype=int)
    integrality[:count] = 1
    lower_bounds = np.zeros(nvars)
    upper_bounds = np.ones(nvars)
    upper_bounds[count + nfoods:] = np.inf
    rows, columns, values, row_lows, row_highs = [], [], [], [], []

    def constraint(entries: dict[int, float], low: float = -np.inf, high: float = np.inf) -> None:
        row = len(row_lows)
        for column, value in entries.items():
            rows.append(row)
            columns.append(column)
            values.append(float(value))
        row_lows.append(low)
        row_highs.append(high)

    constraint({index: 1 for index in range(count)}, 7, 7)
    constraint({index: candidate["cost_twd"] for index, candidate in enumerate(candidates)}, high=config.budget_twd)
    signature_to_candidates: dict[str, list[int]] = defaultdict(list)
    food_to_candidates: dict[str, dict[int, int]] = defaultdict(dict)
    for index, candidate in enumerate(candidates):
        for signature in candidate["signatures"]:
            signature_to_candidates[signature].append(index)
        for food, occurrences in candidate["food_counts"].items():
            food_to_candidates[food][index] = occurrences
    for indices in signature_to_candidates.values():
        if len(indices) > 1:
            constraint({index: 1 for index in indices}, high=1)
    for food, offset in food_index.items():
        entries = {index: -1.0 for index in food_to_candidates[food]}
        entries[count + offset] = 1.0
        constraint(entries, high=0)  # 多樣性變數 <= 出現次數
        repeats = {index: -float(amount) for index, amount in food_to_candidates[food].items()}
        repeats[count + nfoods + offset] = 1.0
        constraint(repeats, low=-4.0)  # 超過4餐的食材次數施加軟性懲罰
    matrix = coo_matrix((values, (rows, columns)), shape=(len(row_lows), nvars)).tocsc()
    solved = milp(
        c=objective, integrality=integrality, bounds=Bounds(lower_bounds, upper_bounds),
        constraints=LinearConstraint(matrix, np.asarray(row_lows), np.asarray(row_highs)),
        options={"time_limit": 8.0, "mip_rel_gap": 0.04, "presolve": True},
    )
    metadata = {
        "solver_status": int(solved.status), "solver_message": str(solved.message),
        "candidate_count": count, "search_method": "Python random候選組合＋SciPy MILP選取7天",
        "search_scope": "有限候選集合；未找到符合條件的組合不能推論所有組合都無解。",
        "reproducibility_note": "同seed可重現候選；求解器版本、時間上限與計算環境仍可能影響最終選擇。",
        "candidate_sampling": "均勻抽樣與成本加權抽樣混合；提高有限預算下的候選覆蓋。",
        "minimum_candidate_day_cost_twd": round(min(candidate["cost_twd"] for candidate in candidates), 2),
    }
    if solved.x is None:
        return None, metadata
    selected = [i for i, value in enumerate(solved.x[:count]) if value > 0.5]
    if len(selected) != 7:
        return None, metadata
    if any(abs(solved.x[i] - 1) > 1e-5 for i in selected):
        return None, metadata
    return selected, metadata


def _verify_result(meals: list[dict[str, Any]], days: list[dict[str, Any]], config: PlanConfig) -> None:
    """對回傳前的實際資料獨立重算硬限制，失敗不回傳看似成功的菜單。"""
    if len(meals) != 21 or len(days) != 7:
        raise RuntimeError("內部檢核失敗：餐數或天數不正確。")
    signatures = []
    for meal in meals:
        for key, value in _totals(meal["components"]).items():
            if not math.isclose(value, meal[key], rel_tol=0, abs_tol=1e-5):
                raise RuntimeError("內部檢核失敗：每餐計算不一致。")
        signatures.append("|".join(sorted(component["food_id"] for component in meal["components"])))
    if len(set(signatures)) != 21:
        raise RuntimeError("內部檢核失敗：同一週出現整餐重複。")
    for day in days:
        daily_meals = [meal for meal in meals if meal["day"] == day["day"]]
        if {meal["meal"] for meal in daily_meals} != set(MEAL_LABELS):
            raise RuntimeError("內部檢核失敗：每日餐別不正確。")
        recalculated = _totals(daily_meals)
        if not config.daily_kcal * (1 - config.tolerance) - 1e-5 <= recalculated["kcal"] <= config.daily_kcal * (1 + config.tolerance) + 1e-5:
            raise RuntimeError("內部檢核失敗：每日熱量超出設定範圍。")
    if _totals(meals)["cost_twd"] > config.budget_twd + 1e-5:
        raise RuntimeError("內部檢核失敗：總花費超過每週預算。")


def generate_plan(foods: pd.DataFrame, config: PlanConfig) -> dict[str, Any]:
    """產生一週21餐。只有全部硬條件通過時，status才是feasible。"""
    config = _validate_config(config)
    checked = validate_foods(foods)
    pools = _food_pools(checked, config)
    missing = []
    for slot in MEAL_LABELS:
        for group in ("grain", "protein"):
            if not pools[slot][group]:
                missing.append(f"{MEAL_LABELS[slot]}的{'主食' if group == 'grain' else '蛋白質來源'}")
        if slot != "breakfast" and not pools[slot]["veg"]:
            missing.append(f"{MEAL_LABELS[slot]}的蔬菜")
    if not _beverages(pools["breakfast"]):
        missing.append("早餐飲品")
    if not any(pools[slot]["fruit"] for slot in MEAL_LABELS):
        missing.append("每日水果")
    if missing:
        return _no_solution(
            config, "missing_food_group", "篩選後缺少" + "、".join(missing) + "；請新增符合偏好的食物或調整排除條件。",
            missing_groups=missing, candidate_count=0,
        )
    rng = random.Random(config.seed)
    candidates, seen = [], set()
    for _ in range(6000):
        candidate = _make_day(pools, config, rng, economy=(len(candidates) % 3 != 0))
        if candidate is None:
            continue
        identity = tuple((meal["signature"], tuple(part["servings"] for part in meal["components"])) for meal in candidate["meals"])
        if identity in seen:
            continue
        seen.add(identity)
        candidates.append(candidate)
        if len(candidates) >= 420:
            break
    if len(candidates) < 7:
        return _no_solution(
            config, "insufficient_candidates",
            "在目前的份量範圍與食物資料中，尚未找到足夠的整日菜單符合熱量條件。請調整目標、擴充資料或更換種子。",
            candidate_count=len(candidates), search_scope="有限候選搜尋，未證明所有組合都無解。",
        )
    food_groups = dict(zip(checked["food_id"], checked["food_group"]))
    selected, metadata = _select_week(candidates, config, food_groups, rng)
    if selected is None:
        return _no_solution(
            config, "candidate_search_no_solution",
            "本次搜尋尚未找到同時符合每週預算、每日熱量與21餐不重複的組合。沒有回傳超支或熱量不符的菜單。"
            "可提高預算、擴充較便宜的食物、減少排除條件或重新產生；這不是對所有可能組合的無解證明。",
            **metadata,
        )
    rng.shuffle(selected)
    meals, days = [], []
    for number, candidate_index in enumerate(selected, start=1):
        candidate = candidates[candidate_index]
        for meal in candidate["meals"]:
            meals.append({"day": number, **meal})
        day_totals = _totals(candidate["meals"])
        difference = day_totals["kcal"] - config.daily_kcal
        days.append({
            "day": number, **day_totals, "kcal_difference": round(difference, 6),
            "kcal_difference_pct": round(difference / config.daily_kcal * 100, 6),
        })
    _verify_result(meals, days, config)
    totals = _totals(meals)
    summary = {
        "total_cost_twd": round(totals["cost_twd"], 2),
        "remaining_budget_twd": round(config.budget_twd - totals["cost_twd"], 2),
        "total_kcal": round(totals["kcal"], 2),
        "avg_daily_kcal": round(totals["kcal"] / 7, 2),
        "avg_daily_protein_g": round(totals["protein_g"] / 7, 2),
        "avg_daily_fat_g": round(totals["fat_g"] / 7, 2),
        "avg_daily_carb_g": round(totals["carb_g"] / 7, 2),
        "meal_count": 21, "unique_meal_count": 21,
        "unique_food_count": len({part["food_id"] for meal in meals for part in meal["components"]}),
        "within_budget": True, "calorie_goal_met": True,
        "min_daily_kcal": min(day["kcal"] for day in days),
        "max_daily_kcal": max(day["kcal"] for day in days),
    }
    return {
        "config": asdict(config), "status": "feasible", "reason_code": "verified_feasible",
        "message": "已產生7天21餐，並通過預算、每日熱量範圍與整餐不重複檢核。食材可在不同餐中再次出現。",
        "meals": meals, "days": days, "summary": summary,
        "metadata": {"nutrition_note": NUTRITION_NOTE, "price_note": PRICE_NOTE, **metadata},
    }
