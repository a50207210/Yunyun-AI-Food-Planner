"""洋洋AI智慧飲食規劃師：Gradio介面與可追溯的展示輸出。"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
from pathlib import Path
import secrets
import tempfile

import pandas as pd
import gradio as gr

from planner import PlanConfig, calculate_food, generate_plan, load_foods
from rag_tools import NutritionAssistant
from course_tools import run_once
import random

BASE = Path(__file__).resolve().parent
DAY_NAMES = {1: "週一", 2: "週二", 3: "週三", 4: "週四", 5: "週五", 6: "週六", 7: "週日"}
MEAL_NAMES = {"breakfast": "早餐", "lunch": "午餐", "dinner": "晚餐"}
DIETS = {"一般飲食": "omnivore", "蛋奶素": "lacto_ovo", "全素": "vegan"}
ALLERGENS = [("黃豆", "soy"), ("蛋", "egg"), ("乳品", "milk"), ("小麥", "wheat"),
             ("花生", "peanut"), ("堅果", "tree_nut"), ("魚", "fish"), ("芝麻", "sesame"), ("甲殼類", "shellfish")]
DEFAULT_MODEL = "openai/gpt-oss-120b"

CSS = """
.gradio-container {max-width:1220px !important; font-family:'Noto Sans TC','Microsoft JhengHei',sans-serif !important;}
.yy-hero {background:linear-gradient(120deg,#143b32,#286653);color:#fff;padding:30px 32px;border-radius:20px;margin-bottom:14px;}
.yy-hero .eyebrow {font-size:12px;letter-spacing:2px;color:#cce5ba;font-weight:700;}
.yy-hero h1 {font-size:30px !important;color:white !important;line-height:1.3;margin:9px 0 !important;}
.yy-hero p {color:#e0ece6;max-width:780px;margin:0;line-height:1.8;}
.yy-metrics {display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:12px 0 20px;}
.yy-metric {border:1px solid #d8e6df;border-radius:14px;padding:17px;background:#f5f9f6;}
.yy-metric strong {display:block;font-size:26px;line-height:1.5;color:#174d3d;}
.yy-metric span {font-size:12px;color:#56685e;}
.yy-chart {padding:14px 20px;border:1px solid #d8e6df;border-radius:14px;background:#fff;}
.yy-bar-row {display:grid;grid-template-columns:35px 1fr 110px;gap:12px;align-items:center;margin:10px 0;font-size:13px;color:#294c3c;}
.yy-bar-track {height:17px;background:#eff3ee;border-radius:6px;overflow:hidden;}
.yy-bar {height:100%;background:#4a8b6e;border-radius:6px;}
.yy-meals {display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:12px 0;}
.yy-meal {border:1px solid #d8e6df;border-radius:14px;padding:18px;background:#fff;}
.yy-meal h3 {margin:0 0 12px;font-size:19px;color:#164f3c;}
.yy-meal ul {padding-left:20px;line-height:1.8;font-size:14px;color:#31483d;}
.yy-meal footer {border-top:1px solid #e0e8e2;padding-top:12px;font-size:13px;color:#48634f;}
.yy-empty {padding:26px;border:1px dashed #bacbc1;border-radius:14px;color:#5f7468;background:#f8faf7;}
.yy-note {font-size:12px;color:#68786d;line-height:1.7;}
@media(max-width:760px) {.yy-metrics{grid-template-columns:repeat(2,1fr)}.yy-meals{grid-template-columns:1fr}.yy-hero{padding:24px}.yy-hero h1{font-size:25px !important}}
"""


def number(value, default=0.0):
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def food_choices(foods):
    return [(str(r["name"]), str(r["food_id"])) for r in foods.to_dict("records")]


def component_text(c):
    grams = number(c.get("grams", c.get("weight_g", c.get("total_g", c.get("serving_g", 0)))))
    servings = number(c.get("servings", 1), 1)
    label = str(c.get("serving_label", ""))
    # 每份基準保留在serving_label；實際份數不改寫成已烹調重量。
    name = str(c.get("name", "")).replace("(代換估算)", "").replace("(教學近似)", "")
    return f'{name} × {servings:g}份' + (f" (每份{label})" if label else f" ({grams:g}g)")


def plan_frames(plan):
    meals, days, details = [], [], []
    for m in plan.get("meals", []):
        meals.append({"星期": DAY_NAMES.get(int(m["day"]), str(m["day"])), "餐別": MEAL_NAMES.get(m["meal"], m["meal"]),
                      "食物組合與份量": "、".join(component_text(c) for c in m.get("components", [])),
                      "熱量(kcal)": round(number(m.get("kcal")), 1), "蛋白質(g)": round(number(m.get("protein_g")), 1),
                      "脂肪(g)": round(number(m.get("fat_g")), 1), "碳水化合物(g)": round(number(m.get("carb_g")), 1),
                      "估計花費(元)": round(number(m.get("cost_twd")), 2)})
        for c in m.get("components", []):
            details.append({"day": m["day"], "meal": m["meal"], **c})
    for d in plan.get("days", []):
        days.append({"星期": DAY_NAMES.get(int(d["day"]), str(d["day"])), "熱量(kcal)": round(number(d.get("kcal")), 1),
                     "蛋白質(g)": round(number(d.get("protein_g")), 1), "脂肪(g)": round(number(d.get("fat_g")), 1),
                     "碳水化合物(g)": round(number(d.get("carb_g")), 1), "估計花費(元)": round(number(d.get("cost_twd")), 2)})
    return pd.DataFrame(meals), pd.DataFrame(days), pd.DataFrame(details)


def summary_html(plan):
    if not plan or plan.get("status") != "feasible":
        return '<div class="yy-empty">設定需求後，這裡會顯示整週支出、預算結餘與每日熱量。</div>'
    days = plan.get("days", [])
    cost = sum(number(d.get("cost_twd")) for d in days)
    kcal = sum(number(d.get("kcal")) for d in days) / 7
    budget = number(plan.get("config", {}).get("budget_twd"))
    target = number(plan.get("config", {}).get("daily_kcal"), 2000)
    cards = [(f"NT$ {cost:,.2f}", "整週教學估價"), (f"NT$ {budget-cost:,.2f}", "預算結餘"),
             (f"{kcal:,.0f} kcal", "每日平均熱量估值"), (str(len(plan.get("meals", []))), "不重複的餐點組合")]
    content = '<div class="yy-metrics">' + "".join(f'<div class="yy-metric"><strong>{v}</strong><span>{label}</span></div>' for v, label in cards) + '</div>'
    max_kcal = max([target * 1.1] + [number(d.get("kcal")) for d in days])
    content += '<div class="yy-chart"><b>每日熱量估值</b><span class="yy-note">　目標 ' + f'{target:,.0f} kcal / 日，容許誤差±10%</span>'
    for d in days:
        kc = number(d.get("kcal"))
        content += f'<div class="yy-bar-row"><span>{DAY_NAMES[int(d["day"])]}</span><div class="yy-bar-track"><div class="yy-bar" style="width:{kc/max_kcal*100:.1f}%"></div></div><span>{kc:,.0f} kcal</span></div>'
    return content + '</div>'


def day_html(plan, day=1):
    if not plan or plan.get("status") != "feasible":
        return '<div class="yy-empty">產生菜單後，可切換星期查看三餐。</div>'
    result = '<div class="yy-meals">'
    for m in plan.get("meals", []):
        if int(m["day"]) != int(day):
            continue
        items = "".join(f'<li>{html.escape(component_text(c))}</li>' for c in m.get("components", []))
        result += f'<section class="yy-meal"><h3>{MEAL_NAMES.get(m["meal"], m["meal"])}</h3><ul>{items}</ul><footer>{number(m.get("kcal")):.0f} kcal · 蛋白質 {number(m.get("protein_g")):.1f}g · NT$ {number(m.get("cost_twd")):.2f}</footer></section>'
    return result + '</div><p class="yy-note">份量依資料列的可食原料重或容量換算；不代表烹調後重量。油脂列是已計入營養與成本的料理用油或堅果，不是額外飲用。</p>'


def write_exports(plan):
    meal_df, day_df, detail_df = plan_frames(plan)
    out = Path(tempfile.mkdtemp(prefix="yangyang_export_"))
    export_files = []
    for name, df in [("一週21餐.csv", meal_df), ("每日營養與預算.csv", day_df), ("食材份量與資料來源.csv", detail_df)]:
        p = out / name
        # 自訂資料可以含文字；匯出給試算表時不把文字當成可執行公式。
        def csv_cell(value):
            if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))):
                return "'" + value
            return value
        df.map(csv_cell).to_csv(p, index=False, encoding="utf-8-sig")
        export_files.append(str(p))
    json_file = out / "飲食規劃完整紀錄.json"
    json_file.write_text(json.dumps(plan, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    export_files.append(str(json_file))
    return export_files


def generate_ui(budget, kcal, diet, excluded, allergens, seed, new_random, foods, old_plan):
    try:
        chosen_seed = secrets.randbelow(2**31 - 1) if new_random else int(seed)
        config = PlanConfig(budget_twd=float(budget), daily_kcal=float(kcal), diet=DIETS[diet],
                            excluded_ids=list(excluded or []), allergens=list(allergens or []), seed=chosen_seed, tolerance=0.10)
        plan = generate_plan(foods, config)
        meal_df, day_df, _ = plan_frames(plan)
        if plan["status"] != "feasible":
            message = "### 尚未找到符合全部條件的菜單\n\n" + str(plan.get("message", "請調整條件再試一次。"))
            return plan, message, summary_html(plan), day_html(plan), meal_df, day_df, [], chosen_seed
        note = str(plan.get("message", "已產生符合目前設定的一週21餐。"))
        message = f"### 一週規劃已完成\n\n{note}\n\n此結果依**食物代換營養估值與教學估價**計算；熱量符合設定不代表所有營養素都足夠。"
        return plan, message, summary_html(plan), day_html(plan), meal_df, day_df, write_exports(plan), chosen_seed
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise gr.Error(f"輸入條件需要調整：{str(exc)[:240]}") from None


def calculator_ui(food_id, grams, target_kcal, foods):
    result = calculate_food(foods, food_id, grams, target_kcal)
    return result


def ask_ui(question, api_key, model, current_plan, target_kcal, foods):
    assistant = NutritionAssistant(foods, BASE / "data" / "knowledge.json")
    t = run_once(question, assistant, key=api_key, model=model or DEFAULT_MODEL, plan=current_plan, target=target_kcal)
    result = t.get("result") or {}
    return t["status"], t["answer"], result.get("retrieved", []), t, result.get("sources", [])


def load_user_csv(path):
    if not path:
        raise gr.Error("請先選擇CSV檔。")
    if Path(path).stat().st_size > 2_000_000:
        raise gr.Error("此教學版請使用小於2MB的食品CSV。")
    try:
        foods = load_foods(path)
        if len(foods) > 500:
            raise ValueError("此教學版最多載入500筆食物。")
    except Exception as exc:
        raise gr.Error(f"CSV無法載入：{str(exc)[:240]}") from None
    choices = food_choices(foods)
    return foods, foods, gr.update(choices=choices, value=[]), gr.update(choices=choices, value=choices[0][1]), f"已載入{len(foods)}筆資料；本次瀏覽工作階段有效。請重新產生菜單。", None, "資料已更新，請重新產生菜單。", summary_html(None), day_html(None), pd.DataFrame(), pd.DataFrame(), []


SLOT_FOODS = {
    "50–100元": ["雞肉飯便當", "鍋燒意麵", "蝦仁炒飯", "乾麵+滷蛋", "滷肉飯+貢丸湯", "蔥抓餅加蛋", "水餃", "雞腿便當", "傳統飯糰", "總匯三明治"],
    "200元": ["夜市平價牛排", "百元小火鍋", "義大利麵", "日式豬排定食", "綜合壽司拼盤", "韓式石鍋拌飯", "泰式打拋豬飯", "舒肥雞胸溫沙拉"],
    "300元": ["中價位沙朗牛排", "海鮮總匯義大利麵", "黑松露野菇燉飯", "韓式烤肉單人餐", "蔬食百匯自助吧", "頂級食材健康餐盒"],
    "放縱餐": ["和牛燒肉吃到飽", "頂級海鮮Buffet", "韓式炸雞全雞餐", "起司披薩", "脆皮烤乳豬特餐", "英式下午茶塔"]}

def spin_slot(budget, filters):
    import re
    patterns={"不吃牛":"牛", "不吃海鮮":"海鮮|魚|蝦|蟹|蛤|蚵|壽司", "不吃麵":"麵|冬粉|米粉|河粉", "不吃香菜":"香菜|麵線|肉圓|羹", "不吃辣":"辣|泰式|麻辣"}
    pool=[x for x in SLOT_FOODS.get(budget,[]) if not any(re.search(patterns[k],x) for k in (filters or []) if k in patterns)]
    if not pool:
        yield '<div class="slot-window">沒有符合條件的餐點，請調整篩選。</div>'
        return
    # 真正隨機抽選；短暫串流模擬第一代拉霸動畫。
    import time
    for _ in range(12):
        yield '<div class="slot-window">'+html.escape(random.choice(pool))+'</div>'
        time.sleep(.08)
    yield '<div class="slot-window winner">🎉 '+html.escape(random.choice(pool))+'</div>'

def build_app():
    foods = load_foods(BASE / "data" / "foods.csv")
    choices = food_choices(foods)
    with gr.Blocks(title="洋洋AI智慧飲食規劃師", analytics_enabled=False) as demo:
        food_state = gr.State(foods)
        plan_state = gr.State(None)
        gr.HTML('<header class="yy-hero"><div class="eyebrow">YUNYUN’S YUMMY FOOD CHOICE · 2.0</div><h1>🎰 洋洋肚子餓 2.0<br>AI智慧飲食規劃師</h1><p>把一週生活費變成看得懂的三餐安排。設定預算與偏好，查看21餐、營養估值與花費，並向有資料來源的營養助手提問。</p></header>')
        gr.Markdown("**實踐大學｜W115040005｜食保系｜謝承洋**　・　一週7天，每日3餐")
        with gr.Tabs():
            with gr.Tab("🎰 今天吃什麼"):
                gr.Markdown("### 延續第一代外食拉霸機\n預算為餐點分類示意，不代表實際店家報價；不納入一週營養計算。")
                slot_budget = gr.Radio(["50–100元", "200元", "300元", "放縱餐"], value="50–100元", label="選擇預算")
                slot_filters = gr.CheckboxGroup(["不吃牛", "不吃海鮮", "不吃麵", "不吃香菜", "不吃辣"], label="飲食偏好（名稱篩選，非過敏原保證）")
                slot_output = gr.HTML('<div class="slot-window">請選擇預算並拉下搖桿</div>')
                slot_button = gr.Button("🎰 拉下 PULL", elem_id="slot-pull", variant="primary")
                slot_button.click(spin_slot, [slot_budget, slot_filters], slot_output)

            with gr.Tab("一週飲食規劃"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=280):
                        gr.Markdown("### 設定這一週")
                        budget = gr.Number(value=1500, label="每週飲食預算(元)", precision=0, minimum=1)
                        target = gr.Number(value=2000, label="每日目標熱量(kcal)", precision=0, minimum=800, maximum=4000)
                        gr.Markdown("熱量請自行設定；2000kcal是程式展示值。")
                        diet = gr.Radio(list(DIETS), value="一般飲食", label="飲食偏好")
                        excluded = gr.Dropdown(choices=choices, value=[], multiselect=True, label="排除不想吃的食物")
                        allergens = gr.CheckboxGroup(choices=ALLERGENS, value=[], label="排除標記含有的過敏原")
                        gr.Markdown("過敏原欄位僅做資料篩選，未涵蓋加工添加物與交叉接觸。")
                        generate = gr.Button("🎰 拉下 PULL｜生成一週21餐", variant="primary", elem_id="generate-plan")
                        regenerate = gr.Button("🔄 不滿意重抽", elem_id="regenerate-plan")
                        with gr.Accordion("設定可重現的候選", open=False):
                            seed = gr.Number(value=42, precision=0, label="隨機種子(供重現候選；求解環境可能影響結果)")
                    with gr.Column(scale=3):
                        status = gr.Markdown("先設定預算與偏好，再產生菜單。")
                        dashboard = gr.HTML(summary_html(None))
                        day = gr.Dropdown(choices=[(v, k) for k, v in DAY_NAMES.items()], value=1, label="查看星期")
                        cards = gr.HTML(day_html(None))
                with gr.Accordion("完整21餐與每日統計", open=False):
                    meal_table = gr.Dataframe(interactive=False, wrap=True, label="21餐明細")
                    day_table = gr.Dataframe(interactive=False, label="每日營養與預算")
                files = gr.File(label="下載規劃結果(CSV與JSON)", file_count="multiple", interactive=False)
                with gr.Accordion("規劃條件與執行紀錄", open=False):
                    plan_json = gr.JSON(label="透明的計算紀錄")
                ins = [budget, target, diet, excluded, allergens, seed]
                outs = [plan_state, status, dashboard, cards, meal_table, day_table, files, seed]
                generate.click(lambda *args: generate_ui(*args[:6], False, *args[6:]), inputs=ins + [food_state, plan_state], outputs=outs, concurrency_limit=1).then(lambda: 1, outputs=day)
                regenerate.click(lambda *args: generate_ui(*args[:6], True, *args[6:]), inputs=ins + [food_state, plan_state], outputs=outs, concurrency_limit=1).then(lambda: 1, outputs=day)
                day.change(day_html, inputs=[plan_state, day], outputs=cards)
                plan_state.change(lambda p: p, inputs=plan_state, outputs=plan_json)

            with gr.Tab("營養計算工具"):
                gr.Markdown("### 指定食物與重量，交給Python計算\n\n計算直接使用CSV數值，並保留資料來源。相似名稱不會自動視為同一種食物。")
                with gr.Row():
                    calc_food = gr.Dropdown(choices=choices, value=choices[0][1], label="食物")
                    calc_grams = gr.Number(value=100, minimum=0, label="可食原料重量(g)／液體近似容量(ml)")
                    calc_target = gr.Number(value=2000, minimum=1, label="每日目標熱量(kcal)")
                calc_btn = gr.Button("計算營養與熱量比例", variant="primary")
                calc_result = gr.JSON(label="Python計算結果")
                calc_btn.click(calculator_ui, inputs=[calc_food, calc_grams, calc_target, food_state], outputs=calc_result)

            with gr.Tab("營養知識問答"):
                gr.Markdown("### 有來源的營養助手\n\n先檢索政府飲食資料，再由Groq模型整理說明。未連線時提供本機檢索摘述。")
                with gr.Accordion("Groq連線設定", open=False):
                    key = gr.Textbox(value="", label="Groq API金鑰（本機私人測試選用）", type="password", visible=False)
                    model = gr.Textbox(value=DEFAULT_MODEL, label="模型ID")
                    gr.Markdown("正式部署請由服務端環境變數 GROQ_API_KEY 設定。公開服務會消耗部署者的 API 額度，請設定存取限制。")
                question = gr.Textbox(label="想問的問題", lines=3, placeholder="例如：營養標示寫每份與每100公克，應該怎麼計算？")
                gr.Examples(examples=[["外食如何搭配全穀雜糧、蔬菜與蛋白質？"], ["營養標示的每份與每100公克有什麼不同？"], ["請計算資料庫中的雞胸肉20公克的熱量、蛋白質、脂肪與碳水化合物，占2000大卡的幾%？"], ["這週菜單的總花費與剩餘預算是多少？"]], inputs=question)
                ask = gr.Button("查詢並回答", variant="primary")
                mode_out = gr.Markdown("目前尚未送出查詢。")
                answer = gr.Markdown()
                with gr.Accordion("查看來源、檢索內容與Tool Use過程", open=False):
                    sources = gr.JSON(label="資料來源")
                    retrieved = gr.JSON(label="檢索段落")
                    trace = gr.JSON(label="工具呼叫紀錄(沒有執行時為空)")
                ask.click(ask_ui, inputs=[question, key, model, plan_state, target, food_state], outputs=[mode_out, answer, retrieved, trace, sources], concurrency_limit=1)

            with gr.Tab("資料與方法"):
                gr.Markdown("### 使用前先了解數值的意思\n\n此版本採政府食物代換表作為營養估計基礎。每列資料的份量、來源與估價基礎均保留在CSV。**價格是教學假設，未包含各店家差異、配送、調味與烹調耗損等實際支出。**\n\n規劃器會檢查預算、熱量、飲食類別、排除項目與餐點組合重複情形；沒有檢查全部微量營養素，因此不把通過檢查稱為個人完整營養處方。")
                source_text = (BASE / "data" / "sources.md").read_text(encoding="utf-8") if (BASE / "data" / "sources.md").exists() else "詳見CSV來源欄位。"
                with gr.Accordion("政府資料來源與估算方法", open=False):
                    gr.Markdown(source_text)
                food_table = gr.Dataframe(value=foods, interactive=False, label="目前使用的食物資料", wrap=True)
                gr.File(value=str(BASE / "data" / "foods.csv"), label="下載原始教學CSV", interactive=False)
                custom_csv = gr.File(label="載入自行整理的CSV(保留相同欄位)", file_types=[".csv"], type="filepath")
                load_csv = gr.Button("檢查並載入資料")
                csv_status = gr.Markdown()
                load_csv.click(load_user_csv, inputs=custom_csv,
                               outputs=[food_state, food_table, excluded, calc_food, csv_status, plan_state, status, dashboard, cards, meal_table, day_table, files]).success(
                                   lambda: (None, "資料已更新，請重新提問。", "", [], [], []),
                                   outputs=[calc_result, mode_out, answer, retrieved, trace, sources])
        plan_state.change(lambda: ("目前菜單已更新；若要詢問預算或菜單摘要，請重新送出問題。", "", [], [], []),
                          outputs=[mode_out, answer, retrieved, trace, sources])
        gr.Markdown("<small>教學專案｜食物代換營養估值＋教學估價｜圖片辨識未納入此版本</small>")
    return demo


CSS += """
.gradio-container {background:#1a1a1a !important; color:#fff !important; --body-text-color:#eee; --body-background-fill:#1a1a1a; --block-background-fill:#222; --block-label-text-color:#eee; --input-background-fill:#151515; --input-text-color:#fff; --border-color-primary:#38696b; --color-accent:#00f3ff; --background-fill-primary:#1a1a1a; --background-fill-secondary:#222; --button-secondary-background-fill:#222; --button-secondary-text-color:#00f3ff; --body-text-color-subdued:#c9d4d4;}
.yy-hero {background:#191919; border:3px solid #00f3ff;box-shadow:0 0 18px #00f3ff,inset 0 0 10px #00f3ff;text-align:center;max-width:780px;margin:20px auto 28px;}
.yy-hero h1 {text-shadow:0 0 8px #fff,0 0 25px #ff007f,0 0 45px #ff007f;}.yy-hero .eyebrow{color:#00f3ff;}.yy-hero p{color:#eee;}
#generate-plan,#slot-pull {background:#ff3b3b !important;color:white !important;font-weight:900;font-size:20px;border:0;box-shadow:0 7px 0 #9c0000;margin-bottom:10px;}
#regenerate-plan{border:2px solid #00f3ff;color:#00f3ff;}
.slot-window{background:#fff;color:#111;border:5px solid #fffb00;box-shadow:0 0 22px #fffb00,inset 0 0 12px #aaa;border-radius:18px;padding:34px 14px;text-align:center;font-size:28px;font-weight:900;margin:20px 5px;}.winner{color:#8b0052;}
.yy-metric,.yy-chart,.yy-meal,.yy-empty{background:#242424;border-color:#00b6bf;color:#eee;}.yy-metric strong,.yy-meal h3{color:#00f3ff;}.yy-metric span,.yy-meal ul,.yy-meal footer,.yy-note,.yy-bar-row{color:#e5e5e5;}.yy-bar-track{background:#363636;}.yy-bar{background:#39ff14;}
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = parser.parse_args()
    if os.getenv("RENDER") and os.getenv("GROQ_API_KEY") and not (os.getenv("APP_USER") and os.getenv("APP_PASSWORD")):
        raise RuntimeError("Render 啟用 Groq 時請同時設定 APP_USER 與 APP_PASSWORD。")
    app = build_app()
    app.queue(max_size=8, default_concurrency_limit=1)
    app.launch(server_name="0.0.0.0", server_port=args.port, share=args.share,
               theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate"), css=CSS,
               show_error=False, auth=(os.environ["APP_USER"], os.environ["APP_PASSWORD"]) if os.getenv("APP_USER") and os.getenv("APP_PASSWORD") else None)


if __name__ == "__main__":
    main()
