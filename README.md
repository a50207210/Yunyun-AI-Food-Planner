# 🎰 洋洋肚子餓 2.0｜洋洋AI智慧飲食規劃師

結合RAG與Tool Use的一週飲食規劃及預算分析系統。

## 功能
- 第一代風格外食拉霸：四種預算分類、五種名稱篩選、串流抽選動畫。保留部分原始餐點作為示範；非實際售價，與一週菜單分開。
- 一週21餐：預算、每日熱量±10%、飲食偏好、排除食物、不重複餐點、重抽、每日統計、CSV與JSON匯出。
- 營養計算：食品CSV份量換算。食品代換估值及自煮食材分攤教學估價，不是外食實價或醫療處方。
- RAG：政府知識段落、中文字元TF-IDF檢索、Groq生成回答。
- Tool Use：依課堂 Agent02，AISuite第一次呼叫模型產生JSON → Python白名單檢查並執行 → 第二次呼叫模型整理實際結果。問答支援單項營養換算、已生成菜單摘要、知識檢索與追問；一週規劃由PULL按鈕直接呼叫Python，並非假裝由AI呼叫。

## 本機啟動
Python 3.11，建議建立虛擬環境。
```sh
pip install -r requirements.txt
python app.py
```
開啟終端機顯示的本機網址（預設7860）。沒有金鑰仍可使用規劃、計算及本機檢索。AI模式需由服務端設定 `GROQ_API_KEY`，預設模型 `openai/gpt-oss-120b`。勿提交金鑰。

## GitHub + Render
1. 在 GitHub 新建獨立 repository，例如 `Yunyun-AI-Food-Planner`，不要覆蓋第一代。
2. 將本資料夾內的檔案與 data、tests 子資料夾上傳至 repository 根目錄（包含 `.gitignore`）。
3. Render 建立 Web Service，連結 repository；Build Command 為 `pip install -r requirements.txt`，Start Command 為 `python app.py`。亦可使用 `render.yaml` Blueprint。
4. 在 Render 的 Environment 設定 `GROQ_API_KEY`；設定 `APP_USER` 與 `APP_PASSWORD` 啟用 Gradio 存取驗證，兩者須同時設定。不要將金鑰寫進公開程式。提供評閱者登入方式時不要公開 API 金鑰。公開未驗證服務可能被他人消耗額度。
5. 部署後測試網站，將實際網址及 GitHub 程式碼連結放入簡報。GitHub Pages 本身只提供靜態網站，無法執行 Gradio/Python。

## 課程與作品來源
- 第一代： https://github.com/a50207210/Yunyun-s-YUMMY-Food-Choice （設計參考；第二代自行改寫介面與規劃器）
- 課堂教材：https://github.com/yenlung/Generative-AI/blob/main/Agent02_Tool_Use%EF%BC%9A%E8%AE%93_AI_%E4%BD%BF%E7%94%A8%E5%B7%A5%E5%85%B7.ipynb （三階段流程參考，依飲食情境改寫）
- 政府來源及數值限制：`data/sources.md`。

## 驗證紀錄與限制
本機 Gradio 6.5.1 介面建構成功；30項 pytest 測試通過（含模擬模型回應，不是真實 Groq 連線）。教材指定 Gradio 6.30.0，此版固定為本機已驗證的6.5.1；AISuite/Groq 套件安裝與真實連線待部署驗證。未建立GitHub repository、未部署Render、未完成真實瀏覽器畫面檢查。第一代煙火、特殊彩蛋及地圖搜尋尚未移植。食物排除並非醫療級過敏篩檢。

```sh
PYTHONPATH=. pytest -q tests
```
測試需要 pytest（`pip install pytest`）。期末報告應保留實際 Prompt、AI生成結果、程式理解與操作截圖，不應將模擬測試當成真實API測試。
