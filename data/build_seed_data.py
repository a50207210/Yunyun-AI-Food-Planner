"""Rebuild the explicitly approximate, source-traceable teaching data.

This does not fetch data or modify any pre-existing knowledge base.
Nutrition uses food-exchange values rather than measured food composition.
All prices, dietary tags, and meal suitability are project assumptions.
"""

from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent
EXCHANGE = "https://www.hpa.gov.tw/Pages/ashx/GetFile.ashx?lang=c&sid=15d1defce77a46f58ffbe78fe2f635ea&type=1"
STANDARDS = "https://www.hpa.gov.tw/Pages/Detail.aspx?nodeid=543&pid=8382"
GUIDE = "https://health.hpa.gov.tw/common/Download.ashx?f=cfd97d0b-f0e7-49b0-9014-e421655c4f4b.pdf&o=%E6%AF%8F%E6%97%A5%E9%A3%B2%E9%A3%9F%E6%8C%87%E5%8D%97%E6%89%8B%E5%86%8A.pdf"
BUFFET = "https://www.hpa.gov.tw/Pages/Detail.aspx?nodeid=4687&pid=11680"
EATING_OUT = "https://www.mohw.gov.tw/cp-3200-22196-1.html"
LABEL = "https://www.fda.gov.tw/tc/includes/GetFile.ashx?id=f636694198793143402"

FIELDS = [
    "food_id", "name", "food_group", "meal_slots", "serving_g", "serving_label",
    "kcal", "protein_g", "fat_g", "carb_g", "fiber_g", "sodium_mg", "price_twd",
    "diet_tags", "allergens", "source_title", "source_url", "nutrition_basis", "price_basis",
]
ALL = "breakfast|lunch|dinner"
MAIN = "lunch|dinner"
VEGAN = "vegan|lacto_ovo|omnivore"
OVO = "lacto_ovo|omnivore"
OMNI = "omnivore"
PRICE_BASIS = "教學假設；自備或自煮之單份食材分攤費；非報價；不含燃料人工與包裝損耗"

rows = []


def add(food_id, name, group, grams, portion, kcal, protein, fat, carb, price,
        diet=VEGAN, allergens="", meals=ALL, page=1, basis="exchange_estimate",
        source_url=EXCHANGE, source_title=None):
    suffix = "(代換估算)" if basis == "exchange_estimate" else "(教學近似)"
    rows.append(dict(zip(FIELDS, [
        food_id, name + suffix, group, meals, grams, portion, kcal, protein, fat, carb,
        "", "", price, diet, allergens,
        source_title or f"國民健康署食物代換表，PDF第{page}頁(網站附件名2019年5月版)",
        source_url, basis, PRICE_BASIS,
    ])))


# One exchange of grains: 70 kcal, 2 g protein, 15 g carbohydrate.
# Weights follow PDF p.7; the brown-rice/full-wheat-bun exchange follows the
# equivalent whole-grain categories on the official Healthy Eating page.
for food_id, name, grams, portion, price, allergens, diet, meals in [
    ("G01", "白飯", 40, "40g熟飯，約1/4碗", 3, "", VEGAN, ALL),
    ("G02", "糙米飯", 40, "40g熟飯，按飯類1/4碗代換", 3.5, "", VEGAN, ALL),
    ("G03", "燕麥片", 20, "20g乾燕麥片，煮水另計", 4, "", VEGAN, ALL),
    ("G04", "地瓜", 55, "55g可食生重，約小地瓜1/2個", 7, "", VEGAN, ALL),
    ("G05", "原味饅頭", 30, "30g，約中型饅頭1/3個；假設無蛋奶配方", 6, "wheat", VEGAN, ALL),
    ("G06", "全麥饅頭", 30, "30g；假設無蛋奶配方", 7, "wheat", VEGAN, ALL),
    ("G07", "全麥吐司", 30, "30g，約1/2至1/3片；保守假設含蛋奶", 6, "wheat|egg|milk", OVO, ALL),
    ("G08", "熟麵條", 60, "60g煮熟清麵，約1/2碗；假設無蛋配方", 5, "wheat", VEGAN, MAIN),
    ("G09", "馬鈴薯", 90, "90g可食生重，約中型1/2個", 8, "", VEGAN, ALL),
    ("G10", "玉米粒", 85, "85g可食部分，依玉米類代換", 12, "", VEGAN, ALL),
    ("G11", "南瓜", 85, "85g可食生重；屬全穀雜糧類", 8, "", VEGAN, MAIN),
]:
    add(food_id, name, "grain", grams, portion, 70, 2, 0, 15, price,
        diet=diet, allergens=allergens, meals=meals, page=7)

# Proteins: explicitly retain raw edible weights. The 55/75-kcal values are
# category estimates. Extra carbohydrates of selected legumes are counted.
for food_id, name, grams, portion, kcal, protein, fat, carb, price, diet, allergens, meals, page in [
    ("P01", "雞胸肉", 30, "30g可食生重；不含烹調油與醬料", 55, 7, 3, 0, 9, OMNI, "", ALL, 3),
    ("P02", "瘦豬大里肌肉", 35, "35g可食生重，約30g熟重；不含額外油醬", 55, 7, 3, 0, 10, OMNI, "", MAIN, 3),
    ("P03", "牛腱", 35, "35g可食生重；不含烹調油與醬料", 55, 7, 3, 0, 16, OMNI, "", MAIN, 3),
    ("P04", "鮭魚", 35, "35g可食生重，約30g熟重；不含額外油醬", 75, 7, 5, 0, 22, OMNI, "fish", MAIN, 5),
    ("P05", "雞蛋", 55, "55g可食生重，約1顆去殼蛋；不含烹調油", 75, 7, 5, 0, 10, OVO, "egg", ALL, 5),
    ("P06", "雞蛋白", 60, "60g可食蛋白生重；本表按低脂蛋白質類估算", 55, 7, 3, 0, 17, OVO, "egg", ALL, 3),
    ("P07", "傳統豆腐", 80, "80g未烹調豆腐；不含額外油醬", 75, 7, 5, 0, 7, VEGAN, "soy", ALL, 5),
    ("P08", "嫩豆腐", 140, "140g未烹調嫩豆腐，約半盒；不含額外油醬", 75, 7, 5, 0, 9, VEGAN, "soy", ALL, 5),
    ("P09", "小方豆干", 40, "40g豆干，約1又1/4片；不含額外油醬", 75, 7, 5, 0, 8, VEGAN, "soy", ALL, 5),
    ("P10", "非油炸豆包", 30, "30g豆包；假設未油炸、未調味", 55, 7, 3, 0, 8, VEGAN, "soy", ALL, 4),
    ("P11", "毛豆仁", 50, "50g可食生重；依表另計5g碳水化合物", 75, 7, 3, 5, 9, VEGAN, "soy", ALL, 4),
    ("P12", "黃豆", 20, "20g乾黃豆，需煮熟；依表另計5g碳水化合物", 75, 7, 3, 5, 4, VEGAN, "soy", ALL, 4),
    ("P13", "黑豆", 25, "25g乾黑豆，需煮熟；依表另計10g碳水化合物", 95, 7, 3, 10, 5, VEGAN, "soy", ALL, 4),
]:
    add(food_id, name, "protein", grams, portion, kcal, protein, fat, carb, price,
        diet=diet, allergens=allergens, meals=meals, page=page)

# Vegetables: source p.8 uses 100 g edible raw weight for one exchange.
for food_id, name, price in [
    ("V01", "高麗菜", 8), ("V02", "花椰菜", 14), ("V03", "菠菜", 12),
    ("V04", "小白菜", 9), ("V05", "空心菜", 10), ("V06", "小黃瓜", 10),
    ("V07", "胡蘿蔔", 7), ("V08", "甜椒", 16), ("V09", "玉米筍", 18),
]:
    add(food_id, name, "veg", 100, "100g可食生重；烹調用油另列", 25, 1, 0, 5, price,
        meals=MAIN, page=8)

# Fruit weights are the edible-weight column, not purchasing weights.
for food_id, name, grams, portion, price, page in [
    ("F01", "香蕉", 70, "70g去皮可食部分，約大蕉1/2根", 7, 10),
    ("F02", "富士蘋果", 130, "130g可食部分，約小型1個", 20, 9),
    ("F03", "柳丁", 130, "130g去皮可食部分，約1個", 12, 9),
    ("F04", "木瓜", 150, "150g去皮去籽可食部分", 15, 9),
    ("F05", "土芭樂", 155, "155g可食部分", 13, 9),
    ("F06", "鳳梨", 110, "110g去皮可食部分", 12, 10),
    ("F07", "火龍果", 110, "110g去皮可食部分", 15, 10),
]:
    add(food_id, name, "fruit", grams, portion, 60, 0, 0, 15, price, page=page)

for food_id, name, grams, portion, kcal, fat, price in [
    ("M01", "全脂鮮奶", 240, "240mL，工具暫按1mL約1g換算", 150, 8, 22),
    ("M02", "低脂鮮奶", 240, "240mL，工具暫按1mL約1g換算", 120, 4, 22),
    ("M03", "無糖優格", 210, "210g，按低脂乳品類代換", 120, 4, 28),
]:
    add(food_id, name, "dairy", grams, portion, kcal, 8, fat, 12, price,
        diet=OVO, allergens="milk", page=2)

add("D01", "無糖豆漿", "drink", 190, "190mL；屬豆魚蛋肉類，工具暫按1mL約1g換算",
    55, 7, 3, 0, 10, allergens="soy", page=4)
for food_id, name, price in [("D02", "白開水", 0), ("D03", "無糖綠茶", 2), ("D04", "無糖紅茶", 2)]:
    add(food_id, name, "drink", 300, "300mL；不加糖奶，工具暫按1mL約1g換算",
        0, 0, 0, 0, price, basis="teaching_assumption",
        source_url=EATING_OUT,
        source_title="國健署外食原則僅支持減少含糖飲；零值為本專案忽略微量成分的教學近似")

for food_id, name, grams, portion, protein, price, allergens in [
    ("O01", "芥花油", 5, "5g，約1茶匙；作為烹調用油", 0, 1, ""),
    ("O02", "橄欖油", 5, "5g，約1茶匙；作為烹調用油", 0, 3, ""),
    ("O03", "無調味杏仁果", 7, "7g，約5粒；蛋白質採表列2g", 2, 6, "tree_nut"),
    ("O04", "無調味花生仁", 13, "13g，約10粒；蛋白質採表列4g", 4, 4, "peanut"),
]:
    add(food_id, name, "fat", grams, portion, 45, protein, 5, 0, price,
        allergens=allergens, page=12 if protein else 11)


def passage(id_, title, text, url, publisher, year, section):
    return dict(id=id_, title=title, text=text, url=url,
                publisher=publisher, year=year, section=section)


knowledge = [
    passage("K01", "均衡飲食與六大類食物",
            "飲食規劃須兼顧全穀雜糧、豆魚蛋肉、乳品、蔬菜、水果，以及油脂與堅果種子六類。各類提供的營養不同，同類也應輪替選擇；只有熱量達標，還不足以判定營養完整。",
            GUIDE, "衛生福利部國民健康署", 2018, "印刷第2至4頁：均衡飲食、分類及份量"),
    passage("K02", "全穀雜糧與主食選擇",
            "主食可搭配糙米、燕麥、地瓜等未精製食材。指南提出至少三分之一主食來自未精製全穀雜糧。玉米、馬鈴薯與南瓜含較多澱粉，安排份量時歸入主食類。",
            GUIDE, "衛生福利部國民健康署", 2018, "印刷第12至13頁：全穀雜糧類"),
    passage("K03", "豆魚蛋肉是多元蛋白質來源",
            "豆製品、魚、蛋和肉可提供蛋白質。指南鼓勵多元選擇豆製品、魚、蛋、家禽與低中脂肉；安排菜單時還要留意烹調用油。",
            GUIDE, "衛生福利部國民健康署", 2018, "印刷第4頁及第14至17頁：豆魚蛋肉類"),
    passage("K04", "豆漿與乳品的食物分類不同",
            "無糖豆漿在食物分類上屬於豆魚蛋肉類。鮮奶與優格則列為乳品類，不能只因兩者都是飲品就當作相同類別。官方份量表以240mL奶作為一份乳品的例子。",
            STANDARDS, "衛生福利部國民健康署", 2024, "豆魚蛋肉類及乳品類；網頁更新2024-12-04"),
    passage("K05", "蔬菜生重與水果可食重量",
            "蔬菜一份以約100g可食生重作為參考，煮熟後體積會依蔬菜種類改變。水果應以去皮、去籽後的可食部分估量；不同水果的一份重量不一定相同。",
            STANDARDS, "衛生福利部國民健康署", 2024, "蔬菜類與水果類份量；網頁更新2024-12-04"),
    passage("K06", "外食自助餐的搭配",
            "挑選自助餐時，可把主食、豆魚蛋肉和不同顏色的蔬菜一起安排。主食可選糙米或五穀飯，主菜偏向簡單清淡的烹調方式，減少油炸選項。",
            BUFFET, "衛生福利部國民健康署", 2019, "自助餐篇；網頁更新2024-11-19"),
    passage("K07", "外食缺少的食物類別可另外補上",
            "自助餐常較少供應乳品與水果，可在一天其他時段安排。水果可依季節輪替，無調味堅果也可分配在餐間；計算全天飲食時，這些食物仍要一併列入。",
            BUFFET, "衛生福利部國民健康署", 2019, "自助餐篇：乳品、水果及堅果提醒"),
    passage("K08", "外食用油與醬料",
            "外食可優先考慮清蒸、汆燙、清燉或涼拌，並請店家減少鹽和醬料。油炸、酥皮、油漬及醃製食品會使原有食材之外的油脂或鈉增加，計算時不能只看食材本身。",
            EATING_OUT, "衛生福利部國民健康署", 2014, "飲食四少：少油、少鹽"),
    passage("K09", "含糖飲料與白開水",
            "外食搭配含糖飲料會增加額外糖與熱量。國健署提倡養成喝白開水的習慣；飲料的配料、糖及奶也應算入整天飲食，不能只計算三餐主菜。",
            EATING_OUT, "衛生福利部國民健康署", 2014, "飲食四少：少糖、少熱量"),
    passage("K10", "營養標示：每份與整包不同",
            "讀營養標示時先確認一份有多重、整包有幾份。吃完整包時，總攝取量要以每份營養數值乘上份數；只讀每份數字，可能低估吃進的熱量與營養素。",
            LABEL, "衛生福利部食品藥物管理署", 2018, "藥物食品安全週報第660期，第4頁：三步看懂營養標示"),
    passage("K11", "營養標示：每100g與實際食用量",
            "使用每100g或每100mL標示計算時，應乘上實際吃喝量再除以100。比較兩項食品也應先統一重量或容量基準；公克與毫升的單位不能直接當成完全相同。",
            LABEL, "衛生福利部食品藥物管理署", 2018, "第4頁營養標示示例；比例換算為本專案的計算說明"),
    passage("K12", "營養標示的單位與每日參考值",
            "熱量以大卡表示，蛋白質、脂肪及碳水化合物通常以g表示，鈉則以mg表示。標示上的每日參考值百分比有固定參考基準，與個人設定的目標熱量百分比應分開解讀。",
            LABEL, "衛生福利部食品藥物管理署", 2018, "第4頁營養標示示例與每日參考值說明"),
    passage("K13", "堅果與烹調用油的份量",
            "油脂與堅果種子屬於同一大類。份量表列出5g烹調油為一份，杏仁果的參考份量為7g；若將油或堅果加入餐點，應把它們納入營養與費用計算。",
            STANDARDS, "衛生福利部國民健康署", 2024, "油脂與堅果種子類；網頁更新2024-12-04"),
    passage("K14", "食物代換估算與食品實測值",
            "食物代換表將同類食物用代表性份量及約略營養值做比較，並註明微量成分。這適合教學估算，不能視為每項商品的檢驗結果；實際產品仍應核對包裝與食用重量。",
            EXCHANGE, "衛生福利部國民健康署", "網站附件2019；PDF首頁2018.12", "PDF第1頁及各類份量表；限制說明為本專案整理"),
]

if __name__ == "__main__":
    with (ROOT / "foods.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "knowledge.json").write_text(
        json.dumps(knowledge, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(rows)} food rows and {len(knowledge)} knowledge passages.")
