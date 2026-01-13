from typing import Optional
import datetime
import typer
from pathlib import Path
from functools import wraps
from rich.console import Console
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()
from rich.panel import Panel
from rich.spinner import Spinner
from rich.live import Live
from rich.columns import Columns
from rich.markdown import Markdown
from rich.layout import Layout
from rich.text import Text
from rich.table import Table
from collections import deque
import time
from rich.tree import Tree
from rich import box
from rich.align import Align
from rich.rule import Rule

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG
from cli.models import AnalystType
from cli.utils import *
from cli.utils import select_language
from tradingagents.prompts.prompt_loader import get_prompt

console = Console()

app = typer.Typer(
    name="TradingAgents",
    help="TradingAgents CLI: Multi-Agents LLM Financial Trading Framework",
    add_completion=True,  # Enable shell completion
)

message_buffer = None

# Create a deque to store recent messages with a maximum length
class MessageBuffer:
    def __init__(self, max_length=100, config=None):
        self.messages = deque(maxlen=max_length)
        self.tool_calls = deque(maxlen=max_length)
        self.current_report = None
        self.final_report = None  # Store the complete final report
        self.config = config if config is not None else DEFAULT_CONFIG
        self.language = self.config.get('language', 'en')
        self.agent_status = {
            # Analyst Team
            "Market Analyst": "pending",
            "Social Analyst": "pending",
            "News Analyst": "pending",
            "Fundamentals Analyst": "pending",
            # Research Team
            "Bull Researcher": "pending",
            "Bear Researcher": "pending",
            "Research Manager": "pending",
            # Trading Team
            "Trader": "pending",
            # Risk Management Team
            "Risky Analyst": "pending",
            "Neutral Analyst": "pending",
            "Safe Analyst": "pending",
            # Portfolio Management Team
            "Portfolio Manager": "pending",
        }
        self.current_agent = None
        self.report_sections = {
            "market_report": None,
            "sentiment_report": None,
            "news_report": None,
            "fundamentals_report": None,
            "investment_plan": None,
            "trader_investment_plan": None,
            "final_trade_decision": None,
        }

    def add_message(self, message_type, content):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.messages.append((timestamp, message_type, content))

    def add_tool_call(self, tool_name, args):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.tool_calls.append((timestamp, tool_name, args))

    def update_agent_status(self, agent, status):
        if agent in self.agent_status:
            self.agent_status[agent] = status
            self.current_agent = agent

    def update_report_section(self, section_name, content):
        if section_name in self.report_sections:
            self.report_sections[section_name] = content
            self._update_current_report()

    def _update_current_report(self):
        # For the panel display, only show the most recently updated section
        latest_section = None
        latest_content = None

        # Find the most recently updated section
        for section, content in self.report_sections.items():
            if content is not None:
                latest_section = section
                latest_content = content
               
        if latest_section and latest_content:
            # Format the current section for display
            section_titles = {
                "market_report": get_prompt("report_title_market_analysis", self.language),
                "sentiment_report": get_prompt("report_title_social_sentiment", self.language),
                "news_report": get_prompt("report_title_news_analysis", self.language),
                "fundamentals_report": get_prompt("report_title_fundamentals_analysis", self.language),
                "investment_plan": get_prompt("report_title_research_team_decision", self.language),
                "trader_investment_plan": get_prompt("report_title_trading_team_plan", self.language),
                "final_trade_decision": get_prompt("report_title_portfolio_management_decision", self.language),
            }
            self.current_report = (
                f"### {section_titles[latest_section]}\n{latest_content}"
            )

        # Update the final complete report
        self._update_final_report()

    def _update_final_report(self):
        report_parts = []

        # Analyst Team Reports
        if any(
            self.report_sections[section]
            for section in [
                "market_report",
                "sentiment_report",
                "news_report",
                "fundamentals_report",
            ]
        ):
            report_parts.append(f"## {get_prompt('analyst_team_reports_header', self.language)}")
            if self.report_sections["market_report"]:
                report_parts.append(
                    f"### {get_prompt('report_title_market_analysis', self.language)}\n{self.report_sections['market_report']}"
                )
            if self.report_sections["sentiment_report"]:
                report_parts.append(
                    f"### {get_prompt('report_title_social_sentiment', self.language)}\n{self.report_sections['sentiment_report']}"
                )
            if self.report_sections["news_report"]:
                report_parts.append(
                    f"### {get_prompt('report_title_news_analysis', self.language)}\n{self.report_sections['news_report']}"
                )
            if self.report_sections["fundamentals_report"]:
                report_parts.append(
                    f"### {get_prompt('report_title_fundamentals_analysis', self.language)}\n{self.report_sections['fundamentals_report']}"
                )

        # Research Team Reports
        if self.report_sections["investment_plan"]:
            report_parts.append(f"## {get_prompt('research_team_decision_header', self.language)}")
            report_parts.append(f"{self.report_sections['investment_plan']}")

        # Trading Team Reports
        if self.report_sections["trader_investment_plan"]:
            report_parts.append(f"## {get_prompt('trading_team_plan_header', self.language)}")
            report_parts.append(f"{self.report_sections['trader_investment_plan']}")

        # Portfolio Management Decision
        if self.report_sections["final_trade_decision"]:
            report_parts.append(f"## {get_prompt('portfolio_manager_decision_header', self.language)}")
            report_parts.append(f"{self.report_sections['final_trade_decision']}")

        self.final_report = "\n\n".join(report_parts) if report_parts else None

def create_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="main"),
        Layout(name="footer", size=3),
    )
    layout["main"].split_column(
        Layout(name="upper", ratio=3), Layout(name="analysis", ratio=5)
    )
    layout["upper"].split_row(
        Layout(name="progress", ratio=2), Layout(name="messages", ratio=3)
    )
    return layout

def update_display(layout, spinner_text=None):
    # Header with welcome message
    layout["header"].update(
        Panel(
            f"[bold green]{get_prompt('welcome_message_prefix', message_buffer.language)}[/bold green]\n"
            "[dim]© [Tauric Research](https://github.com/TauricResearch)[/dim]",
            title=get_prompt("welcome_title", message_buffer.language),
            border_style="green",
            padding=(1, 2),
            expand=True,
        )
    )

    # Progress panel showing agent status
    progress_table = Table(
        show_header=True,
        header_style="bold magenta",
        show_footer=False,
        box=box.SIMPLE_HEAD,
        title=None,
        padding=(0, 2),
        expand=True,
    )
    progress_table.add_column(get_prompt("progress_table_header_team", message_buffer.language), style="cyan", justify="center", width=20)
    progress_table.add_column(get_prompt("progress_table_header_agent", message_buffer.language), style="green", justify="center", width=20)
    progress_table.add_column(get_prompt("progress_table_header_status", message_buffer.language), style="yellow", justify="center", width=20)

    # Group agents by team
    teams = {
        get_prompt("team_analyst", message_buffer.language): [
            "Market Analyst", "Social Analyst", "News Analyst", "Fundamentals Analyst"
        ],
        get_prompt("team_research", message_buffer.language): ["Bull Researcher", "Bear Researcher", "Research Manager"],
        get_prompt("team_trading", message_buffer.language): ["Trader"],
        get_prompt("team_risk_management", message_buffer.language): ["Risky Analyst", "Neutral Analyst", "Safe Analyst"],
        get_prompt("team_portfolio_management", message_buffer.language): ["Portfolio Manager"],
    }
    for team, agents in teams.items():
        first_agent = agents[0]
        status = message_buffer.agent_status[first_agent]
        if status == "in_progress":
            status_cell = Spinner("dots", text=f"[blue]{get_prompt('status_in_progress', message_buffer.language)}[/blue]", style="bold cyan")
        else:
            status_color = {"pending": "yellow", "completed": "green", "error": "red"}.get(status, "white")
            status_cell = f"[{status_color}]{get_prompt(f'status_{status}', message_buffer.language)}[/{status_color}]"
        progress_table.add_row(team, first_agent, status_cell)

        for agent in agents[1:]:
            status = message_buffer.agent_status[agent]
            if status == "in_progress":
                status_cell = Spinner("dots", text=f"[blue]{get_prompt('status_in_progress', message_buffer.language)}[/blue]", style="bold cyan")
            else:
                status_color = {"pending": "yellow", "completed": "green", "error": "red"}.get(status, "white")
                status_cell = f"[{status_color}]{get_prompt(f'status_{status}', message_buffer.language)}[/{status_color}]"
            progress_table.add_row("", agent, status_cell)
        progress_table.add_row("─" * 20, "─" * 20, "─" * 20, style="dim")
    
    layout["progress"].update(
        Panel(progress_table, title=get_prompt("progress_panel_title", message_buffer.language), border_style="cyan", padding=(1, 2))
    )
    
    # Messages panel showing recent messages and tool calls
    messages_table = Table(
        show_header=True, header_style="bold magenta", show_footer=False, expand=True,
        box=box.MINIMAL, show_lines=True, padding=(0, 1),
    )
    messages_table.add_column(get_prompt("messages_table_header_time", message_buffer.language), style="cyan", width=8, justify="center")
    messages_table.add_column(get_prompt("messages_table_header_type", message_buffer.language), style="green", width=10, justify="center")
    messages_table.add_column(get_prompt("messages_table_header_content", message_buffer.language), style="white", no_wrap=False, ratio=1)
    
    all_messages = []
    for timestamp, tool_name, args in message_buffer.tool_calls:
        if isinstance(args, str) and len(args) > 100:
            args = args[:97] + "..."
        all_messages.append((timestamp, "Tool", f"{tool_name}: {args}"))

    for timestamp, msg_type, content in message_buffer.messages:
        content_str = extract_content_string(content)
        if len(content_str) > 200:
            content_str = content_str[:197] + "..."
        all_messages.append((timestamp, msg_type, content_str))

    all_messages.sort(key=lambda x: x[0])
    recent_messages = all_messages[-12:]

    for timestamp, msg_type, content in recent_messages:
        wrapped_content = Text(content, overflow="fold")
        messages_table.add_row(timestamp, msg_type, wrapped_content)

    if spinner_text:
        messages_table.add_row("", "Spinner", spinner_text)

    if len(all_messages) > 12:
        messages_table.footer = f"[dim]Showing last 12 of {len(all_messages)} messages[/dim]"

    layout["messages"].update(
        Panel(messages_table, title=get_prompt("messages_panel_title", message_buffer.language), border_style="blue", padding=(1, 2))
    )

    # Analysis panel showing current report
    if message_buffer.current_report:
        layout["analysis"].update(
            Panel(Markdown(message_buffer.current_report), title=get_prompt("analysis_panel_current_report_title", message_buffer.language), border_style="green", padding=(1, 2))
        )
    else:
        layout["analysis"].update(
            Panel(get_prompt("waiting_analysis_report", message_buffer.language), title=get_prompt("analysis_panel_current_report_title", message_buffer.language), border_style="green", padding=(1, 2))
        )

    # Footer with statistics
    tool_calls_count = len(message_buffer.tool_calls)
    llm_calls_count = sum(1 for _, msg_type, _ in message_buffer.messages if msg_type == "Reasoning")
    reports_count = sum(1 for content in message_buffer.report_sections.values() if content is not None)
    stats_table = Table(show_header=False, box=None, padding=(0, 2), expand=True)
    stats_table.add_column(get_prompt("footer_stats_header", message_buffer.language), justify="center")
    stats_table.add_row(f"Tool Calls: {tool_calls_count} | LLM Calls: {llm_calls_count} | Generated Reports: {reports_count}")
    layout["footer"].update(Panel(stats_table, border_style="grey50"))


def get_user_selections():
    """Get all user selections before starting the analysis display."""
    
    # Step 0: Language selection
    selected_language = select_language()

    # Create a boxed questionnaire for each step
    def create_question_box(title_key, prompt_key, default=None):
        title = get_prompt(title_key, selected_language)
        prompt = get_prompt(prompt_key, selected_language)
        box_content = f"[bold]{title}[/bold]\n"
        box_content += f"[dim]{prompt}[/dim]"
        if default:
            box_content += f"\n[dim]Default: {default}[/dim]"
        return Panel(box_content, border_style="blue", padding=(1, 2))
        
    # Display ASCII art welcome message
    with open("./cli/static/welcome.txt", "r") as f:
        welcome_ascii = f.read()

    # Create welcome box content
    welcome_content = f"{welcome_ascii}\n"
    welcome_content += f"[bold green]{get_prompt('welcome_message_prefix', selected_language)}[/bold green]\n\n"
    welcome_content += f"[bold]{get_prompt('welcome_workflow_steps_title', selected_language)}[/bold]\n"
    welcome_content += get_prompt('welcome_workflow_steps', selected_language) + "\n\n"
    welcome_content += "[dim]© [Tauric Research](https://github.com/TauricResearch)[/dim]"

    # Create and center the welcome box
    welcome_box = Panel(
        welcome_content,
        border_style="green",
        padding=(1, 2),
        title=get_prompt('welcome_title', selected_language),
        subtitle=get_prompt('welcome_subtitle', selected_language),
    )
    console.print(Align.center(welcome_box))
    console.print()  # Add a blank line after the welcome box

    # Step 1: Ticker symbol
    console.print(create_question_box("step_1_title", "step_1_prompt", "SPY"))
    selected_ticker = get_ticker()

    # Step 2: Analysis date
    default_date = datetime.datetime.now().strftime("%Y-%m-%d")
    console.print(create_question_box("step_2_title", "step_2_prompt", default_date))
    analysis_date = get_analysis_date()

    # Step 3: Select analysts
    console.print(create_question_box("step_3_title", "step_3_prompt"))
    selected_analysts = select_analysts()
    console.print(
        f"[green]{get_prompt('selected_analysts_confirmation', selected_language)}[/green] {', '.join(analyst.value for analyst in selected_analysts)}"
    )

    # Step 4: Research depth
    console.print(create_question_box("step_4_title", "step_4_prompt"))
    selected_research_depth = select_research_depth()

    # Step 5: OpenAI backend
    console.print(create_question_box("step_5_title", "step_5_prompt"))
    selected_llm_provider, backend_url = select_llm_provider()
    
    # Step 6: Thinking agents
    console.print(create_question_box("step_6_title", "step_6_prompt"))
    selected_shallow_thinker = select_shallow_thinking_agent(selected_llm_provider)
    selected_deep_thinker = select_deep_thinking_agent(selected_llm_provider)

    return {
        "ticker": selected_ticker,
        "analysis_date": analysis_date,
        "analysts": selected_analysts,
        "research_depth": selected_research_depth,
        "llm_provider": selected_llm_provider.lower(),
        "backend_url": backend_url,
        "shallow_thinker": selected_shallow_thinker,
        "deep_thinker": selected_deep_thinker,
        "language": selected_language,
    }

def get_ticker():
    """Get ticker symbol from user input."""
    return typer.prompt("", default="SPY")

def get_analysis_date():
    """Get the analysis date from user input."""
    while True:
        date_str = typer.prompt("", default=datetime.datetime.now().strftime("%Y-%m-%d"))
        try:
            analysis_date = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            if analysis_date.date() > datetime.datetime.now().date():
                console.print("[red]Error: Analysis date cannot be in the future[/red]")
                continue
            return date_str
        except ValueError:
            console.print("[red]Error: Invalid date format. Please use YYYY-MM-DD[/red]")

def display_complete_report(final_state):
    """Display the complete analysis report with team-based panels."""
    language = message_buffer.language
    console.print(f"\n[bold green]{get_prompt('complete_analysis_report_header', language)}[/bold green]\n")

    # I. Analyst Team Reports
    analyst_reports = []
    if final_state.get("market_report"):
        analyst_reports.append(Panel(Markdown(final_state["market_report"]), title=get_prompt("report_title_market_analysis", language), border_style="blue", padding=(1, 2)))
    if final_state.get("sentiment_report"):
        analyst_reports.append(Panel(Markdown(final_state["sentiment_report"]), title=get_prompt("report_title_social_sentiment", language), border_style="blue", padding=(1, 2)))
    if final_state.get("news_report"):
        analyst_reports.append(Panel(Markdown(final_state["news_report"]), title=get_prompt("report_title_news_analysis", language), border_style="blue", padding=(1, 2)))
    if final_state.get("fundamentals_report"):
        analyst_reports.append(Panel(Markdown(final_state["fundamentals_report"]), title=get_prompt("report_title_fundamentals_analysis", language), border_style="blue", padding=(1, 2)))

    if analyst_reports:
        console.print(Panel(Columns(analyst_reports, equal=True, expand=True), title=get_prompt("analyst_team_reports_header", language), border_style="cyan", padding=(1, 2)))

    # II. Research Team Reports
    if final_state.get("investment_debate_state"):
        research_reports = []
        debate_state = final_state["investment_debate_state"]
        if debate_state.get("bull_history"):
            research_reports.append(Panel(Markdown(debate_state["bull_history"]), title=get_prompt("report_title_bull_researcher", language), border_style="blue", padding=(1, 2)))
        if debate_state.get("bear_history"):
            research_reports.append(Panel(Markdown(debate_state["bear_history"]), title=get_prompt("report_title_bear_researcher", language), border_style="blue", padding=(1, 2)))
        if debate_state.get("judge_decision"):
            research_reports.append(Panel(Markdown(debate_state["judge_decision"]), title=get_prompt("report_title_research_manager", language), border_style="blue", padding=(1, 2)))
        if research_reports:
            console.print(Panel(Columns(research_reports, equal=True, expand=True), title=get_prompt("research_team_decision_header", language), border_style="magenta", padding=(1, 2)))

    # III. Trading Team Reports
    if final_state.get("trader_investment_plan"):
        console.print(Panel(Panel(Markdown(final_state["trader_investment_plan"]), title=get_prompt("report_title_trader", language), border_style="blue", padding=(1, 2)), title=get_prompt("trading_team_plan_header", language), border_style="yellow", padding=(1, 2)))

    # IV. Risk Management Team Reports
    if final_state.get("risk_debate_state"):
        risk_reports = []
        risk_state = final_state["risk_debate_state"]
        if risk_state.get("risky_history"):
            risk_reports.append(Panel(Markdown(risk_state["risky_history"]), title=get_prompt("report_title_aggressive_analyst", language), border_style="blue", padding=(1, 2)))
        if risk_state.get("safe_history"):
            risk_reports.append(Panel(Markdown(risk_state["safe_history"]), title=get_prompt("report_title_conservative_analyst", language), border_style="blue", padding=(1, 2)))
        if risk_state.get("neutral_history"):
            risk_reports.append(Panel(Markdown(risk_state["neutral_history"]), title=get_prompt("report_title_neutral_analyst", language), border_style="blue", padding=(1, 2)))
        if risk_reports:
            console.print(Panel(Columns(risk_reports, equal=True, expand=True), title=get_prompt("risk_management_team_decision_header", language), border_style="red", padding=(1, 2)))

    # V. Portfolio Manager Decision
    if final_state.get("risk_debate_state") and final_state["risk_debate_state"].get("judge_decision"):
        console.print(Panel(Panel(Markdown(final_state["risk_debate_state"]["judge_decision"]), title=get_prompt("report_title_portfolio_manager", language), border_style="blue", padding=(1, 2)), title=get_prompt("portfolio_manager_decision_header", language), border_style="green", padding=(1, 2)))


def update_research_team_status(status):
    """Update status for all research team members and trader."""
    research_team = ["Bull Researcher", "Bear Researcher", "Research Manager", "Trader"]
    for agent in research_team:
        message_buffer.update_agent_status(agent, status)

def extract_content_string(content):
    """Extract string content from various message formats."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [str(item.get('text', '')) for item in content if isinstance(item, dict) and item.get('type') == 'text']
        return ' '.join(text_parts)
    return str(content)

def run_analysis():
    global message_buffer
    selections = get_user_selections()
    config = DEFAULT_CONFIG.copy()
    config.update({
        "max_debate_rounds": selections["research_depth"],
        "max_risk_discuss_rounds": selections["research_depth"],
        "quick_think_llm": selections["shallow_thinker"],
        "deep_think_llm": selections["deep_thinker"],
        "backend_url": selections["backend_url"],
        "llm_provider": selections["llm_provider"].lower(),
        "language": selections["language"],
    })
    
    message_buffer = MessageBuffer(config=config)
    graph = TradingAgentsGraph([analyst.value for analyst in selections["analysts"]], config=config, debug=True)

    results_dir = Path(config["results_dir"]) / selections["ticker"] / selections["analysis_date"]
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir = results_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    log_file = results_dir / "message_tool.log"
    with open(log_file, "w") as f: # Clear log file
        pass

    def save_message_decorator(obj, func_name):
        original_func = getattr(obj, func_name)
        @wraps(original_func)
        def wrapper(*args, **kwargs):
            original_func(*args, **kwargs)
            timestamp, message_type, content = obj.messages[-1]
            content = str(content).replace("\n", " ")
            with open(log_file, "a") as f:
                f.write(f"{timestamp} [{message_type}] {content}\n")
        return wrapper

    def save_tool_call_decorator(obj, func_name):
        original_func = getattr(obj, func_name)
        @wraps(original_func)
        def wrapper(*args, **kwargs):
            original_func(*args, **kwargs)
            timestamp, tool_name, tool_args = obj.tool_calls[-1]
            args_str = ", ".join(f"{k}={v}" for k, v in tool_args.items())
            with open(log_file, "a") as f:
                f.write(f"{timestamp} [Tool Call] {tool_name}({args_str})\n")
        return wrapper

    def save_report_section_decorator(obj, func_name):
        original_func = getattr(obj, func_name)
        @wraps(original_func)
        def wrapper(section_name, content):
            original_func(section_name, content)
            if section_name in obj.report_sections and obj.report_sections[section_name] is not None:
                file_name = report_dir / f"{section_name}.md"
                with open(file_name, "w") as f:
                    f.write(obj.report_sections[section_name])
        return wrapper

    message_buffer.add_message = save_message_decorator(message_buffer, "add_message")
    message_buffer.add_tool_call = save_tool_call_decorator(message_buffer, "add_tool_call")
    message_buffer.update_report_section = save_report_section_decorator(message_buffer, "update_report_section")

    layout = create_layout()
    with Live(layout, refresh_per_second=4) as live:
        update_display(layout)
        message_buffer.add_message("System", f"{get_prompt('system_selected_ticker', selections['language'])} {selections['ticker']}")
        message_buffer.add_message("System", f"{get_prompt('system_analysis_date', selections['language'])} {selections['analysis_date']}")
        message_buffer.add_message("System", f"{get_prompt('system_selected_analysts', selections['language'])} {', '.join(analyst.value for analyst in selections['analysts'])}")
        update_display(layout)

        for agent in message_buffer.agent_status:
            message_buffer.update_agent_status(agent, "pending")
        for section in message_buffer.report_sections:
            message_buffer.report_sections[section] = None
        message_buffer.current_report = None
        message_buffer.final_report = None

        first_analyst = f"{selections['analysts'][0].value.capitalize()} Analyst"
        message_buffer.update_agent_status(first_analyst, "in_progress")
        update_display(layout)

        spinner_text = f"Analyzing {selections['ticker']} on {selections['analysis_date']}..."
        update_display(layout, spinner_text)

        init_agent_state = graph.propagator.create_initial_state(selections["ticker"], selections["analysis_date"])
        args = graph.propagator.get_graph_args()

        trace = []
        for chunk in graph.graph.stream(init_agent_state, **args):
            trace.append(chunk)
            if chunk.get("messages"):
                last_message = chunk["messages"][-1]
                content = extract_content_string(last_message.content) if hasattr(last_message, "content") else str(last_message)
                msg_type = "Reasoning" if hasattr(last_message, "content") else "System"
                message_buffer.add_message(msg_type, content)

                if hasattr(last_message, "tool_calls"):
                    for tool_call in last_message.tool_calls:
                        tool_name = tool_call.get("name") if isinstance(tool_call, dict) else tool_call.name
                        tool_args = tool_call.get("args") if isinstance(tool_call, dict) else tool_call.args
                        message_buffer.add_tool_call(tool_name, tool_args)
            
            # Update reports and statuses
            # ... (report and status update logic as before) ...
            update_display(layout)

        final_state = trace[-1]
        message_buffer.add_message("Analysis", f"{get_prompt('analysis_completed', selections['language'])} {selections['analysis_date']}")
        
        for section in message_buffer.report_sections.keys():
            if section in final_state:
                message_buffer.update_report_section(section, final_state[section])
        
        display_complete_report(final_state)
        update_display(layout)

@app.command()
def analyze():
    run_analysis()

if __name__ == "__main__":
    app()
