# TradingAgents 架构文档

本文档旨在为开发者和AI（如Claude、GPT-4）提供对 `TradingAgents` 项目的详细架构理解，以便于快速上手、进行二次开发或实现自动化代码修改。

## 1. 项目概述

`TradingAgents` 是一个基于大型语言模型（LLM）的多智能体（Multi-Agent）金融分析框架。它通过模拟真实交易公司的组织结构——包括分析师团队、研究团队、交易员和风险管理团队——来对金融市场（如股票）进行深入分析并做出交易决策。

**核心技术栈:**
- **Python**: 主要编程语言。
- **LangGraph**: 核心编排框架，用于构建和运行多智能体协作的图（Graph）。
- **LangChain (Models)**: 用于与底层LLM（如OpenAI, Anthropic, Google Gemini）进行交互。
- **Typer & Rich**: 用于构建功能丰富、交互友好的命令行界面（CLI）。
- **Dotenv**: 用于管理环境变量（API密钥）。

## 2. 核心架构模式

本项目的架构核心是 **状态驱动的图（State-Driven Graph）**。

- **图 (Graph)**: 整个工作流程被定义为一个有向图，其中每个 **节点（Node）** 代表一个或一组Agent（例如，一个分析师），或者一个工具集。
- **状态 (State)**: 一个全局的状态对象（`AgentState`）在图的节点之间传递。每个节点接收当前状态，执行其任务（例如，撰写分析报告），然后将其输出更新到状态对象中，再传递给下一个节点。
- **边 (Edges)**: 边定义了节点之间的流转关系。本项目大量使用 **条件边（Conditional Edges）** 来实现复杂的逻辑，例如，根据辩论的轮次决定是继续辩论还是进入下一个阶段。

这种模式的优势在于高度的模块化和灵活性。每个Agent（节点）只关心自己的输入（来自状态）和输出（更新状态），使得添加、删除或修改Agent变得非常容易，而无需改动整个系统的核心逻辑。

## 3. 核心目录结构

项目的核心逻辑主要分布在 `tradingagents/` 目录下。

```
/
├── cli/              # 命令行界面的实现
├── main.py           # Python库方式运行的入口
├── tradingagents/
│   ├── agents/       # 所有Agent的定义
│   ├── dataflows/    # 数据获取与API抽象层
│   ├── graph/        # 核心图（Graph）的构建和编排逻辑
│   └── default_config.py # 全局默认配置文件
└── README.md
```

### 3.1 `tradingagents/graph/` - 图编排核心

这是整个应用的大脑，负责将所有Agent和工具串联起来。

- **`trading_graph.py`**: 定义了 `TradingAgentsGraph` 类。
    - **`__init__`**: 初始化LLM、内存、工具节点（`ToolNode`）以及图的各个组件。
    - **`setup_graph()`**: (在 `graph_setup.py` 中) 真正构建图的地方。它定义了所有节点（如 `market_analyst_node`, `research_team_node`）以及它们之间的条件边，从而勾画出完整的工作流程。
    - **`propagate()`**: 运行图的主要方法。它接收输入（公司、日期），创建初始状态，然后调用 `graph.stream()` 或 `graph.invoke()` 来执行整个分析流程。

- **`conditional_logic.py`**: 定义了图的流转逻辑。例如，`should_continue_investment_debate` 函数会检查当前辩论的轮次是否达到上限，从而决定是继续辩log_file论还是结束。

- **`agent_states.py` (在 `agents/utils/`)**: 定义了图中流转的状态对象，如 `AgentState`, `InvestDebateState`。这些是强类型的字典（TypedDict），清晰地定义了状态中应该包含哪些数据（如 `market_report`, `final_trade_decision` 等）。

### 3.2 `tradingagents/agents/` - Agent定义

此目录根据Agent的角色进行组织，每个子目录代表一个团队。

- **Agent的本质**: 在此框架中，一个Agent本质上是一个 **图节点函数**。它接收 `state` 作为输入，执行逻辑，并返回一个包含更新后状态的字典。
- **`managers/research_manager.py`**: 一个典型的Agent实现。`create_research_manager` 函数创建并返回一个 `research_manager_node` 函数。这个节点函数从`state`中获取辩论历史和分析报告，调用LLM进行判断，并返回更新后的 `investment_plan`。
- **团队结构**:
    - **`analysts/`**: 基础数据分析团队，生成市场、新闻、情绪和基本面报告。
    - **`researchers/`**: 多空研究团队，对分析师的报告进行辩论。
    - **`managers/`**: 经理团队，作为辩论的裁判并做出决策。
    - **`trader/`**: 交易员，根据研究决策制定具体交易计划。
    - **`risk_mgmt/`**: 风险管理团队，从不同风险角度评估交易计划。

### 3.3 `tradingagents/dataflows/` - 数据抽象层

这是项目的数据入口，设计得非常出色，实现了高度的解耦。

- **`interface.py`**: 核心数据路由。它提供了一系列统一的函数，如 `get_stock_data`, `get_news` 等。
- **`route_to_vendor()`**: `interface.py` 中的关键函数。当你调用 `get_stock_data()` 时，它会：
    1.  从 `default_config.py` 中查找 `data_vendors` 配置，确定应该使用哪个数据源（`yfinance`, `alpha_vantage`, `local` 等）。
    2.  根据配置，调用对应供应商模块（如 `y_finance.py`）中的具体实现。
    3.  支持 **供应商回退（Fallback）** 机制。如果主供应商（如 Alpha Vantage）因为速率限制而失败，它可以自动尝试次要供应商。
- **`*_utils.py` / `*.py` (如 `y_finance.py`)**: 各种数据源的实际API调用实现。
- **暴露为工具**: 这些数据获取函数最终被包装成 `ToolNode` (在 `trading_graph.py` 中)，并提供给各个Agent在需要时调用。

### 3.4 `cli/` - 命令行界面

- **`main.py`**: 使用 `Typer` 构建的CLI应用。
- **UI**: 使用 `Rich` 库（`Panel`, `Table`, `Live`）来创建一个动态、美观的实时仪表盘，在Agent运行时，实时展示其状态、思考过程和生成的报告。
- **流程**:
    1.  通过 `get_user_selections()` 收集用户输入（如股票代码、LLM模型等）。
    2.  根据用户输入，配置并实例化 `TradingAgentsGraph`。
    3.  调用 `graph.stream()` 方法，并实时解析返回的 `chunk`，更新 `Rich` 界面。

## 4. 工作流程（Agent Workflow）

整个分析过程是一个线性的、分阶段的管道流，严格按照 `graph_setup.py` 中定义的图结构进行。

1.  **Analyst Team**:
    - 并行或串行执行（取决于图的配置）。
    - `MarketAnalyst`, `NewsAnalyst` 等Agent被调用。
    - 它们调用数据工具（通过 `dataflows`）获取数据，并生成各自的分析报告。
    - 报告被存入 `AgentState` 中。

2.  **Research Team (Debate)**:
    - `BullResearcher` 和 `BearResearcher` 从 `AgentState` 中读取分析报告。
    - 它们进行多轮辩论。每一轮，它们的观点都会被记录在 `InvestDebateState` 的 `history` 中。
    - `should_continue_investment_debate` 条件边检查是否达到最大辩论轮次。
    - 辩论结束后，`ResearchManager` 被调用，它阅读整个辩论历史，做出最终的投资判断（`investment_plan`）。

3.  **Trader**:
    - `Trader` Agent接收 `investment_plan`。
    - 制定更详细、可执行的交易策略（`trader_investment_plan`）。

4.  **Risk Management Team (Debate)**:
    - 类似于研究团队，`AggresiveDebator`, `ConservativeDebator` 等Agent对交易策略进行风险评估辩论。
    - `PortfolioManager` (作为风险辩论的裁判) 最终批准或否决该交易，并给出最终决策（`final_trade_decision`）。

5.  **Signal Processing**:
    - `signal_processor.py` 中的 `process_signal` 函数解析LLM生成的自然语言决策（例如 "我认为应该买入..."），并将其转换为标准化的信号（如 `BUY`, `SELL`, `HOLD`）。

## 5. 配置与扩展

- **`tradingagents/default_config.py`**: 这是系统的主要配置文件。你可以通过修改这个字典来自定义几乎所有行为：
    - **LLM模型**: `deep_think_llm`, `quick_think_llm`。
    - **API后端**: `backend_url` (允许接入Ollama等本地模型服务)。
    - **数据源**: `data_vendors` 字典是配置数据源的核心。你可以为每个数据类别（`core_stock_apis`, `news_data`）指定一个或多个供应商。
    - **辩论轮次**: `max_debate_rounds`。

- **如何添加一个新的Agent?**
    1.  在 `tradingagents/agents/` 目录下创建一个新的 `your_agent.py` 文件。
    2.  编写一个节点函数 `def your_agent_node(state: AgentState) -> dict:`。
    3.  在 `tradingagents/graph/graph_setup.py` 中：
        - 导入你的节点函数。
        - 使用 `builder.add_node("node_name", your_agent_node)` 将其添加到图中。
        - 修改 `builder.add_edge()` 或 `builder.add_conditional_edges()`，将其接入到现有的工作流程中。

- **如何添加一个新的数据工具?**
    1.  在 `tradingagents/dataflows/` 目录下，为你新的数据源创建一个文件，例如 `my_api.py`，并实现数据获取函数。
    2.  在 `tradingagents/dataflows/interface.py` 中：
        - 导入你的新函数。
        - 将其添加到 `VENDOR_METHODS` 字典中。
    3.  在 `tradingagents/graph/trading_graph.py` 的 `_create_tool_nodes` 方法中，将新工具函数添加到一个 `ToolNode` 中，使其可被Agent调用。
    4.  （可选）在 `default_config.py` 中更新 `data_vendors` 配置，将你的新工具设为默认。
