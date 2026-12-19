# US Stock Intelligence Network (美股本地情报收集与三引擎辅助决策终端)

专为美股打造的**本地优先（Local-First）**情报网络，融合三大决策维度：
1. **长期基本面引擎**：成长、毛利/净利/ROE、现金流、估值水位与华尔街预期差。
2. **短期事件驱动引擎**：SEC EDGAR 官方免费 API（10-K / 10-Q / 8-K / Form 4 内部人交易）+ 多源美股快讯与宏观 RSS 自动去重分级。
3. **量化择时买卖点引擎**：EMA20/50/200 趋势结构、20日 VWAP、RSI(14)、MACD、相对大盘 SPY 超额收益、布林带宽收缩及 **ATR 动态止损 / 止盈位**。

---

## 快速启动（Windows）

| 脚本 | 作用 |
| :--- | :--- |
| 双击 `run_collect.bat` | 手动执行一次全量数据采集与三引擎融合分析 |
| 双击 `run_dashboard.bat` | 启动本地金融终端看板（浏览器访问 `http://localhost:8501`） |
| 双击 `run_scheduler.bat` | 启动美东时区后台定时任务（盘前早报 / 盘中每30分钟事件扫描 / 盘后量化复盘） |

## 如何使用你的 Gemini 会员套餐 / API

1. **方式 A：直接使用 Gemini 网页会员版（零 API 费）**
   - 打开本地看板 → 切换到 **「🧠 Gemini 会员深研工作台」**。
   - 选中任意股票，点击 Prompt 右上角一键复制，直接粘贴到 [gemini.google.com](https://gemini.google.com/) 即可用你的会员最高级模型做深度投研。
2. **方式 B：接入免费/付费 Gemini API 实现全自动分析**
   - 前往 [Google AI Studio](https://aistudio.google.com/apikey) 免费申请一个 `GEMINI_API_KEY`。
   - 打开项目根目录的 `.env` 文件，填入 `GEMINI_API_KEY=你的密钥`，保存后在看板点「全量刷新」即可自动启用 `gemini-3.5-flash-lite` 事件快筛与 `gemini-3.5-flash` 深度研报。

## 后续高级扩展
- **Finnhub / FRED**：在 `.env` 填入免费申请的 `FINNHUB_API_KEY` 即可解锁额外公司新闻流。
- **RSSHub（X / Reddit / 财联社等）**：安装 Docker Desktop 后在项目目录执行 `docker compose up -d` 即可一键拉起本地 RSSHub + Redis。
- **Obsidian 知识图谱**：直接用 Obsidian 打开本项目的 `vault/` 文件夹，即可浏览系统每日自动沉淀的个股档案和每日简报。
