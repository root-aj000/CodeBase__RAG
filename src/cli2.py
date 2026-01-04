"""
Codebase RAG - Advanced Command Line Interface

A powerful CLI with real-time progress, live statistics, and futuristic UI.
"""

import sys
import os
import logging
import time
import signal
from pathlib import Path
from typing import Optional, List
from datetime import datetime

import typer
from rich.console import Console, Group
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn
from rich.panel import Panel
from rich.syntax import Syntax
from rich.live import Live
from rich.layout import Layout
from rich.text import Text
from rich.align import Align
from rich import box
from rich.columns import Columns
from rich.rule import Rule
from rich.style import Style
from rich.tree import Tree

from .config import load_config, get_config
from .parser.typescript_parser import TypeScriptParser
from .parser.extractor import SymbolExtractor
from .parser.chunker import CodeChunker
from .embeddings.codebert import CodeBERTEmbedder
from .embeddings.cache import EmbeddingCache
from .storage.chroma_store import ChromaStore
from .storage.graph_store import GraphStore
from .query.search_engine import SearchEngine
from .output.formatter import OutputFormatter
from .output.exporter import Exporter

# Initialize Typer app
app = typer.Typer(
    name="codebase-rag",
    help="🚀 Advanced RAG system for large TypeScript/JavaScript codebases",
    add_completion=False,
)

console = Console()

# Configure logging to suppress during CLI operations
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Global flag for graceful shutdown
_shutdown_requested = False


def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    global _shutdown_requested
    _shutdown_requested = True
    console.print("\n[yellow]⚠️  Shutdown requested... finishing current task[/]")


def create_header() -> Panel:
    """Create the stylized header for A.J--000."""
    header_art = r"""
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║     █████╗        ██╗            ██████╗  ██████╗  ██████╗                 ║
    ║    ██╔══██╗       ██║           ██╔═████╗██╔═████╗██╔═████╗                ║
    ║    ███████║       ██║           ██║██╔██║██║██╔██║██║██╔██║                ║
    ║    ██╔══██║  ██   ██║           ████╔╝██║████╔╝██║████╔╝██║                ║
    ║    ██║  ██║  ╚█████╔╝   ██╗██╗  ╚██████╔╝╚██████╔╝╚██████╔╝                ║
    ║    ╚═╝  ╚═╝   ╚════╝    ╚═╝╚═╝   ╚═════╝  ╚═════╝  ╚═════╝                 ║
    ║                           A.J--000                                         ║
    ║                    [ CODEBASE RAG SYSTEM ]                                 ║
    ╚═══════════════════════════════════════════════════════════════════════════╝"""
    
    return Panel(
        Text(header_art, style="bold cyan", justify="center"),
        border_style="bright_blue",
        box=box.DOUBLE,
        padding=(0, 1),
    )


def create_mini_header(path: str, elapsed_str: str) -> Panel:
    """Create a compact header for the live display."""
    header_text = Text()
    # header_text.append("  █▀█    █    █▀▀▀█ █▀▀▀█ █▀▀▀█  ", style="bold cyan")
    # header_text.append("│ ", style="dim")
    header_text.append("A.J--000", style="bold yellow")
    header_text.append(" │ ", style="dim")
    # header_text.append(f"⏱️ {elapsed_str}", style="bold white")
    
    return Panel(
        header_text,
        title=f"[bold white]🚀 INDEXING: {path}[/]",
        border_style="bright_blue",
        box=box.HEAVY,
    )


def create_stats_table(stats: dict) -> Table:
    """Create statistics table."""
    table = Table(show_header=False, box=box.SIMPLE, padding=(0, 1), expand=True)
    table.add_column("Metric", style="cyan", width=18)
    table.add_column("Value", style="bold green", justify="right", width=10)
    
    for key, value in stats.items():
        table.add_row(key, str(value))
    
    return table


def create_activity_list(activities: List[str], max_items: int = 6) -> Text:
    """Create activity log text."""
    recent = activities[-max_items:] if activities else ["Waiting..."]
    
    text = Text()
    for i, activity in enumerate(recent):
        is_last = i == len(recent) - 1
        style = "bold white" if is_last else "dim"
        prefix = "▸ " if is_last else "  "
        # Truncate long messages
        activity_short = activity[:42] + "..." if len(activity) > 45 else activity
        text.append(f"{prefix}{activity_short}\n", style=style)
    
    return text


def create_file_list(files: List[str], max_files: int = 6) -> Text:
    """Create recent files text."""
    recent = files[-max_files:] if files else ["None"]
    
    text = Text()
    for f in recent:
        display_path = f[:40] + "..." if len(f) > 43 else f
        text.append(f"  📄 {display_path}\n", style="dim")
    
    return text


def create_process_graph(current_phase: str, phase_progress: dict) -> Table:
    """Create a visual process graph showing pipeline stages."""
    phases = ["Scanning", "Parsing", "Extracting", "Chunking", "Embedding", "Graphing", "Storing"]
    phase_icons = ["🔍", "📝", "⚡", "✂️", "🧠", "🔗", "💾"]
    
    current_idx = phases.index(current_phase) if current_phase in phases else -1
    
    # Create table for the graph
    table = Table(show_header=False, box=box.SIMPLE, expand=True, padding=(0, 1))
    table.add_column("Icon", width=3)
    table.add_column("Phase", width=11)
    table.add_column("Status", width=4, justify="center")
    table.add_column("Progress", width=25)
    table.add_column("Pct", width=5, justify="right")
    
    for i, (phase, icon) in enumerate(zip(phases, phase_icons)):
        if i < current_idx:
            # Completed
            status = "[green]✅[/]"
            bar = "[green]" + "█" * 20 + "[/]"
            pct = "[green]100%[/]"
            phase_style = "green"
        elif i == current_idx:
            # In progress
            prog = phase_progress.get(phase, 0)
            filled = int(20 * prog / 100)
            status = "[cyan]⚡[/]"
            bar = "[cyan]" + "█" * filled + "[/][dim]" + "░" * (20 - filled) + "[/]"
            pct = f"[bold cyan]{prog:3}%[/]"
            phase_style = "bold cyan"
        else:
            # Pending
            status = "[dim]○[/]"
            bar = "[dim]" + "░" * 20 + "[/]"
            pct = "[dim]  0%[/]"
            phase_style = "dim"
        
        table.add_row(
            icon,
            f"[{phase_style}]{phase}[/]",
            status,
            bar,
            pct,
        )
    
    return table


def create_flow_indicator(current_phase: str) -> Text:
    """Create the flow indicator line."""
    phases = ["Scanning", "Parsing", "Extracting", "Chunking", "Embedding", "Graphing", "Storing"]
    current_idx = phases.index(current_phase) if current_phase in phases else -1
    
    flow = Text("  Flow: ")
    for i, phase in enumerate(phases):
        if i < current_idx:
            flow.append("●", style="bold green")
        elif i == current_idx:
            flow.append("◉", style="bold cyan")
        else:
            flow.append("○", style="dim")
        
        if i < len(phases) - 1:
            if i < current_idx:
                flow.append("──", style="green")
            elif i == current_idx:
                flow.append("──", style="cyan")
            else:
                flow.append("──", style="dim")
    
    flow.append(" → ", style="dim")
    flow.append("🎯", style="bold yellow")
    
    return flow


class LiveIndexer:
    """Real-time indexer with live UI updates."""
    
    def __init__(self, config):
        self.config = config
        self.stats = {
            "Files Found": 0,
            "Files Parsed": 0,
            "Symbols": 0,
            "Chunks": 0,
            "Embeddings": 0,
            "Dependencies": 0,
        }
        self.activities = []
        self.recent_files = []
        self.current_phase = "Initializing"
        self.phase_progress = {
            "Scanning": 0,
            "Parsing": 0,
            "Extracting": 0,
            "Chunking": 0,
            "Embedding": 0,
            "Graphing": 0,
            "Storing": 0,
        }
        self.start_time = None
        self._last_update = 0
        self._update_interval = 0.15  # Minimum seconds between updates
    
    def log_activity(self, message: str):
        """Log an activity."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.activities.append(f"[{timestamp}] {message}")
        # Keep only last 20 activities
        if len(self.activities) > 20:
            self.activities = self.activities[-20:]
    
    def update_phase_progress(self, phase: str, progress: int):
        """Update progress for a specific phase."""
        self.phase_progress[phase] = min(100, max(0, progress))
    
    def add_recent_file(self, file_path: str):
        """Add a file to recent files list."""
        self.recent_files.append(file_path)
        if len(self.recent_files) > 15:
            self.recent_files = self.recent_files[-15:]
    
    def get_elapsed_str(self) -> str:
        """Get formatted elapsed time."""
        if self.start_time:
            elapsed = time.time() - self.start_time
            return f"{int(elapsed // 60)}m {int(elapsed % 60)}s"
        return "0s"
    
    def should_update(self) -> bool:
        """Check if enough time has passed for an update."""
        now = time.time()
        if now - self._last_update >= self._update_interval:
            self._last_update = now
            return True
        return False
    
    def create_dashboard(self, progress: Progress) -> Panel:
        """Create the live dashboard."""
        # Header
        header = create_mini_header(self.config.codebase.path, self.get_elapsed_str())
        
        # Process graph
        graph_table = create_process_graph(self.current_phase, self.phase_progress)
        flow_indicator = create_flow_indicator(self.current_phase)
        
        graph_panel = Panel(
            Group(graph_table, flow_indicator),
            title="[bold white]📈 Pipeline Progress[/]",
            border_style="blue",
            box=box.ROUNDED,
        )
        
        # Stats panel
        stats_table = create_stats_table(self.stats)
        stats_panel = Panel(
            stats_table,
            title="[bold white]📊 Stats[/]",
            border_style="green",
            box=box.ROUNDED,
        )
        
        # Activity panel
        activity_text = create_activity_list(self.activities)
        activity_panel = Panel(
            activity_text,
            title="[bold white]📋 Activity[/]",
            border_style="yellow",
            box=box.ROUNDED,
        )
        
        # Files panel
        files_text = create_file_list(self.recent_files)
        files_panel = Panel(
            files_text,
            title="[bold white]📂 Recent Files[/]",
            border_style="magenta",
            box=box.ROUNDED,
        )
        
        # Info row using columns
        info_row = Columns([stats_panel, activity_panel, files_panel], equal=True, expand=True)
        
        # Progress panel
        progress_panel = Panel(
            progress,
            title="[bold white]⏳ Current Task[/]",
            border_style="cyan",
            box=box.ROUNDED,
        )
        
        # Combine everything
        dashboard = Panel(
            Group(
                header,
                Text(""),
                graph_panel,
                Text(""),
                info_row,
                Text(""),
                progress_panel,
            ),
            border_style="bright_blue",
            box=box.DOUBLE,
            padding=(0, 1),
        )
        
        return dashboard
    
    def run(self, path: str, force: bool = False):
        """Run the indexing with live UI."""
        global _shutdown_requested
        _shutdown_requested = False
        
        # Set up signal handler
        original_handler = signal.signal(signal.SIGINT, signal_handler)
        
        self.start_time = time.time()
        self.config.codebase.path = path
        
        codebase_path = Path(path)
        if not codebase_path.exists():
            console.print(f"[red]❌ Error: Path does not exist: {path}[/red]")
            raise typer.Exit(1)
        
        # Print initial header
        console.print(create_header())
        console.print()
        
        # Create progress
        progress = Progress(
            SpinnerColumn(spinner_name="dots", style="cyan"),
            TextColumn("[bold blue]{task.description}[/]", justify="left"),
            BarColumn(bar_width=25, style="cyan", complete_style="green", finished_style="bright_green"),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
            expand=False,
        )
        
        try:
            with Live(
                self.create_dashboard(progress), 
                console=console, 
                refresh_per_second=2,  # Lower refresh rate to prevent blinking
                transient=False,  # Keep output after exit
            ) as live:
                
                def safe_update():
                    """Update the live display if enough time has passed."""
                    if self.should_update():
                        live.update(self.create_dashboard(progress))
                
                # Phase 1: Scan files
                self.current_phase = "Scanning"
                self.update_phase_progress("Scanning", 0)
                self.log_activity("Scanning for TS/JS files...")
                safe_update()
                
                if _shutdown_requested:
                    return self._handle_shutdown(progress, live)
                
                parser = TypeScriptParser(base_path=path)
                
                all_files = []
                exclude_dirs = set(self.config.codebase.exclude_dirs)
                extensions = set(self.config.codebase.extensions)
                
                dir_count = 0
                for root, dirs, files in os.walk(codebase_path):
                    if _shutdown_requested:
                        return self._handle_shutdown(progress, live)
                    
                    dirs[:] = [d for d in dirs if d not in exclude_dirs]
                    dir_count += 1
                    
                    for file in files:
                        if any(file.endswith(ext) for ext in extensions):
                            all_files.append(os.path.join(root, file))
                    
                    if dir_count % 50 == 0:
                        self.update_phase_progress("Scanning", min(95, dir_count // 3))
                        safe_update()
                
                total_files = len(all_files)
                self.stats["Files Found"] = total_files
                self.update_phase_progress("Scanning", 100)
                self.log_activity(f"Found {total_files} files")
                safe_update()
                
                if total_files == 0:
                    self.log_activity("No files found!")
                    live.update(self.create_dashboard(progress))
                    time.sleep(1)
                    return
                
                # Phase 2: Parse files
                if _shutdown_requested:
                    return self._handle_shutdown(progress, live)
                
                self.current_phase = "Parsing"
                self.update_phase_progress("Parsing", 0)
                self.log_activity("Parsing with tree-sitter...")
                
                parse_task = progress.add_task("Parsing", total=total_files)
                parsed_files = []
                
                for i, file_path in enumerate(all_files):
                    if _shutdown_requested:
                        return self._handle_shutdown(progress, live)
                    
                    rel_path = os.path.relpath(file_path, path)
                    self.add_recent_file(rel_path)
                    
                    parsed = parser.parse_file(file_path)
                    if parsed:
                        parsed_files.append(parsed)
                        self.stats["Files Parsed"] = len(parsed_files)
                    
                    progress.update(parse_task, completed=i + 1)
                    self.update_phase_progress("Parsing", int((i + 1) / total_files * 100))
                    
                    if i % 50 == 0:
                        safe_update()
                
                progress.remove_task(parse_task)
                self.update_phase_progress("Parsing", 100)
                self.log_activity(f"✓ Parsed {len(parsed_files)} files")
                safe_update()
                
                # Phase 3: Extract symbols
                if _shutdown_requested:
                    return self._handle_shutdown(progress, live)
                
                self.current_phase = "Extracting"
                self.update_phase_progress("Extracting", 0)
                self.log_activity("Extracting symbols...")
                
                extract_task = progress.add_task("Extracting", total=len(parsed_files))
                extractor = SymbolExtractor()
                all_symbols = []
                
                for i, parsed in enumerate(parsed_files):
                    if _shutdown_requested:
                        return self._handle_shutdown(progress, live)
                    
                    symbols = extractor.extract_from_parsed_file(parsed)
                    all_symbols.extend(symbols)
                    self.stats["Symbols"] = len(all_symbols)
                    progress.update(extract_task, completed=i + 1)
                    self.update_phase_progress("Extracting", int((i + 1) / len(parsed_files) * 100))
                    
                    if i % 100 == 0:
                        safe_update()
                
                progress.remove_task(extract_task)
                self.update_phase_progress("Extracting", 100)
                self.log_activity(f"✓ Found {len(all_symbols)} symbols")
                safe_update()
                
                # Phase 4: Create chunks
                if _shutdown_requested:
                    return self._handle_shutdown(progress, live)
                
                self.current_phase = "Chunking"
                self.update_phase_progress("Chunking", 0)
                self.log_activity("Creating chunks...")
                
                chunk_task = progress.add_task("Chunking", total=len(parsed_files))
                chunker = CodeChunker(config=self.config)
                
                all_chunks = []
                for current, total, chunks in chunker.chunk_all_with_progress(parsed_files, all_symbols):
                    if _shutdown_requested:
                        return self._handle_shutdown(progress, live)
                    
                    all_chunks = chunks
                    self.stats["Chunks"] = len(chunks)
                    progress.update(chunk_task, completed=current)
                    self.update_phase_progress("Chunking", int(current / total * 100) if total > 0 else 0)
                    safe_update()
                
                progress.remove_task(chunk_task)
                self.update_phase_progress("Chunking", 100)
                self.log_activity(f"✓ Created {len(all_chunks)} chunks")
                safe_update()
                
                # Phase 5: Build dependency graph
                if _shutdown_requested:
                    return self._handle_shutdown(progress, live)
                
                self.current_phase = "Graphing"
                self.update_phase_progress("Graphing", 0)
                self.log_activity("Building dependency graph...")
                
                graph_task = progress.add_task("Graphing", total=100)
                graph_store = GraphStore(config=self.config)
                graph_store.initialize()
                
                progress.update(graph_task, completed=50)
                self.update_phase_progress("Graphing", 50)
                safe_update()
                
                graph_store.build_from_parsed_files(parsed_files)
                graph_stats = graph_store.get_stats()
                self.stats["Dependencies"] = graph_stats.get("total_edges", 0)
                
                progress.update(graph_task, completed=100)
                progress.remove_task(graph_task)
                self.update_phase_progress("Graphing", 100)
                self.log_activity(f"✓ Mapped {self.stats['Dependencies']} deps")
                safe_update()
                
                # Phase 6: Generate embeddings
                if _shutdown_requested:
                    return self._handle_shutdown(progress, live)
                
                self.current_phase = "Embedding"
                self.update_phase_progress("Embedding", 0)
                self.log_activity("Loading CodeBERT model...")
                safe_update()
                
                embedder = CodeBERTEmbedder(config=self.config)
                if not embedder.initialize():
                    self.log_activity("❌ Failed to init model!")
                    live.update(self.create_dashboard(progress))
                    raise typer.Exit(1)
                
                self.log_activity("Generating embeddings...")
                
                embed_task = progress.add_task("Embedding", total=len(all_chunks))
                all_embeddings = []
                batch_size = self.config.embeddings.batch_size
                
                for i in range(0, len(all_chunks), batch_size):
                    if _shutdown_requested:
                        embedder.cleanup()
                        return self._handle_shutdown(progress, live)
                    
                    batch = all_chunks[i:i + batch_size]
                    texts = [chunk.full_content for chunk in batch]
                    
                    embeddings = embedder.embed_texts(texts)
                    if embeddings is not None:
                        all_embeddings.extend(embeddings)
                    
                    self.stats["Embeddings"] = len(all_embeddings)
                    completed = min(i + batch_size, len(all_chunks))
                    progress.update(embed_task, completed=completed)
                    self.update_phase_progress("Embedding", int(completed / len(all_chunks) * 100))
                    safe_update()
                
                progress.remove_task(embed_task)
                self.update_phase_progress("Embedding", 100)
                self.log_activity(f"✓ Generated {len(all_embeddings)} embeddings")
                safe_update()
                
                # Cleanup embedder
                embedder.cleanup()
                
                # Phase 7: Store in ChromaDB
                if _shutdown_requested:
                    return self._handle_shutdown(progress, live)
                
                self.current_phase = "Storing"
                self.update_phase_progress("Storing", 0)
                self.log_activity("Storing in vector DB...")
                
                store_task = progress.add_task("Storing", total=100)
                vector_store = ChromaStore(config=self.config)
                
                if force:
                    vector_store.clear()
                
                progress.update(store_task, completed=50)
                self.update_phase_progress("Storing", 50)
                safe_update()
                
                added = vector_store.add_chunks(all_chunks, all_embeddings)
                
                progress.update(store_task, completed=100)
                progress.remove_task(store_task)
                self.update_phase_progress("Storing", 100)
                self.log_activity(f"✓ Stored {added} chunks")
                safe_update()
                
                # Final
                elapsed = time.time() - self.start_time
                self.log_activity(f"🎉 Complete! {int(elapsed // 60)}m {int(elapsed % 60)}s")
                live.update(self.create_dashboard(progress))
                time.sleep(1)
        
        except KeyboardInterrupt:
            console.print("\n[yellow]⚠️  Interrupted by user[/]")
        
        finally:
            # Restore original signal handler
            signal.signal(signal.SIGINT, original_handler)
        
        # Print final summary
        self._print_summary()
    
    def _handle_shutdown(self, progress: Progress, live: Live):
        """Handle graceful shutdown."""
        self.log_activity("⚠️ Shutting down...")
        live.update(self.create_dashboard(progress))
        time.sleep(0.5)
        console.print("\n[yellow]⚠️  Indexing interrupted. Partial progress may be saved.[/]")
    
    def _print_summary(self):
        """Print the final summary."""
        elapsed = time.time() - self.start_time
        
        console.print()
        console.print(Rule(style="green"))
        
        summary_table = Table(
            title="✅ Indexing Summary",
            box=box.DOUBLE_EDGE,
            border_style="green",
            title_style="bold green",
            expand=False,
        )
        summary_table.add_column("Metric", style="cyan", width=20)
        summary_table.add_column("Value", style="bold white", justify="right", width=15)
        
        summary_table.add_row("Files Parsed", str(self.stats["Files Parsed"]))
        summary_table.add_row("Symbols Found", str(self.stats["Symbols"]))
        summary_table.add_row("Chunks Created", str(self.stats["Chunks"]))
        summary_table.add_row("Dependencies", str(self.stats["Dependencies"]))
        summary_table.add_row("Embeddings", str(self.stats["Embeddings"]))
        summary_table.add_row("Time", f"{int(elapsed // 60)}m {int(elapsed % 60)}s")
        
        console.print(Align.center(summary_table))
        console.print()


@app.command()
def index(
    path: str = typer.Argument(..., help="Path to the codebase to index"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
    force: bool = typer.Option(False, "--force", "-f", help="Force re-index all files"),
):
    """
    🔍 Index a codebase for semantic search.
    
    Parses TypeScript/JavaScript files, extracts symbols, generates embeddings,
    and stores them in the local vector database.
    """
    config = load_config(config_path)
    
    indexer = LiveIndexer(config)
    indexer.run(path, force)


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(10, "--top", "-k", help="Number of results"),
    strategy: str = typer.Option("hybrid", "--strategy", "-s", help="Search strategy: semantic, keyword, hybrid"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
):
    """
    🔎 Search the indexed codebase.
    
    Uses semantic search to find relevant code based on natural language queries.
    """
    config = load_config(config_path)
    
    console.print(create_header())
    console.print()
    
    search_header = Panel(
        Align.center(Text(f"🔎 Searching: \"{query}\"", style="bold white")),
        style="on dark_blue",
        box=box.DOUBLE,
    )
    console.print(search_header)
    console.print()
    
    with console.status("[bold cyan]⚡ Searching...[/]", spinner="dots"):
        search_engine = SearchEngine(config=config)
        results = search_engine.search(
            query=query,
            top_k=top_k,
            strategy=strategy,
        )
    
    if not results:
        console.print(Panel("[yellow]No results found.[/]", border_style="yellow"))
        raise typer.Exit(0)
    
    table = Table(
        title=f"📊 Found {len(results)} Results",
        show_header=True,
        header_style="bold white on dark_blue",
        box=box.ROUNDED,
        border_style="cyan",
        title_style="bold cyan",
    )
    
    table.add_column("#", style="bold cyan", width=3, justify="center")
    table.add_column("📁 File", style="cyan", max_width=45)
    table.add_column("🏷️ Symbol", style="green")
    table.add_column("📦 Type", style="yellow")
    table.add_column("📍 Lines", style="dim", justify="center")
    table.add_column("📈 Score", style="magenta bold", justify="right")
    
    for i, result in enumerate(results, 1):
        score_color = "green" if result.score > 0.7 else "yellow" if result.score > 0.4 else "red"
        table.add_row(
            str(i),
            result.relative_path[:42] + "..." if len(result.relative_path) > 45 else result.relative_path,
            result.symbol_name or "—",
            result.symbol_type or "—",
            f"{result.start_line}-{result.end_line}",
            f"[{score_color}]{result.score:.1%}[/]",
        )
    
    console.print(table)
    console.print()
    console.print(Panel(
        "[dim]💡 Tip: Use[/] [bold cyan]query[/] [dim]command to generate LLM context[/]",
        border_style="dim",
    ))


@app.command()
def query(
    query: str = typer.Argument(..., help="Query for context generation"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file path"),
    format: str = typer.Option("markdown", "--format", "-f", help="Output format: markdown, json"),
    top_k: int = typer.Option(15, "--top", "-k", help="Number of results to include"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
):
    """
    📄 Generate LLM-ready context file.
    """
    config = load_config(config_path)
    
    console.print(create_header())
    console.print()
    
    header = Panel(
        Align.center(Text("📄 Generating Context", style="bold white")),
        subtitle=f"[dim]{query[:60]}...[/]" if len(query) > 60 else f"[dim]{query}[/]",
        style="on dark_blue",
        box=box.DOUBLE,
    )
    console.print(header)
    console.print()
    
    with console.status("[bold cyan]⚡ Searching and formatting...[/]", spinner="dots"):
        search_engine = SearchEngine(config=config)
        results = search_engine.search(query=query, top_k=top_k)
        
        exporter = Exporter(config=config)
        exported_path = exporter.export(
            query=query,
            results=results,
            output_path=output,
            format=format,
        )
    
    success_content = Table(show_header=False, box=None, padding=(0, 2))
    success_content.add_column("Label", style="cyan")
    success_content.add_column("Value", style="bold white")
    
    success_content.add_row("📁 Output", exported_path)
    success_content.add_row("📊 Results", str(len(results)))
    success_content.add_row("📝 Format", format.upper())
    
    console.print(Panel(
        success_content,
        title="[bold green]✅ Context Generated[/]",
        border_style="green",
        box=box.ROUNDED,
    ))
    
    if results and format == "markdown":
        console.print()
        console.print("[bold]Preview:[/]")
        code = results[0].content[:500] + "..." if len(results[0].content) > 500 else results[0].content
        console.print(Syntax(code, "typescript", theme="monokai", line_numbers=True))


@app.command()
def deps(
    file_path: str = typer.Argument(..., help="File path to analyze"),
    depth: int = typer.Option(2, "--depth", "-d", help="Dependency depth"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
):
    """
    🔗 Show dependencies for a file.
    """
    config = load_config(config_path)
    
    console.print(create_header())
    console.print()
    
    console.print(Panel(
        Align.center(Text(f"🔗 Analyzing: {file_path}", style="bold white")),
        style="on dark_blue",
        box=box.DOUBLE,
    ))
    console.print()
    
    graph_store = GraphStore(config=config)
    graph_store.initialize()
    
    # Imports
    deps_list = graph_store.get_dependencies(file_path, depth=depth)
    
    if deps_list:
        table = Table(
            title="⬇️ Imports (Dependencies)",
            show_header=True,
            header_style="bold white on dark_green",
            box=box.ROUNDED,
            border_style="green",
        )
        table.add_column("File", style="cyan")
        table.add_column("Import", style="yellow")
        table.add_column("Depth", style="dim", justify="center")
        
        for dep in deps_list:
            table.add_row(dep["target"], dep.get("import_source", ""), str(dep["depth"]))
        
        console.print(table)
    else:
        console.print(Panel("[dim]No imports found[/]", border_style="dim"))
    
    console.print()
    
    # Dependents
    dependents = graph_store.get_dependents(file_path, depth=depth)
    
    if dependents:
        table = Table(
            title="⬆️ Imported By",
            show_header=True,
            header_style="bold white on dark_red",
            box=box.ROUNDED,
            border_style="red",
        )
        table.add_column("File", style="cyan")
        table.add_column("Depth", style="dim", justify="center")
        
        for dep in dependents:
            table.add_row(dep["source"], str(dep["depth"]))
        
        console.print(table)
    else:
        console.print(Panel("[dim]No dependents found[/]", border_style="dim"))
    
    # Metrics
    console.print()
    importance = graph_store.get_file_importance(file_path)
    
    metrics = Table(show_header=False, box=box.ROUNDED, border_style="magenta")
    metrics.add_column("Metric", style="cyan")
    metrics.add_column("Value", style="bold white", justify="right")
    
    metrics.add_row("In-degree", str(importance["in_degree"]))
    metrics.add_row("Out-degree", str(importance["out_degree"]))
    metrics.add_row("Centrality", f"{importance['centrality']:.6f}")
    
    if importance.get("is_hub"):
        metrics.add_row("Status", "[bold yellow]⭐ Hub[/]")
    
    console.print(Panel(metrics, title="[bold]📊 Metrics[/]", border_style="magenta"))


@app.command()
def stats(
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
):
    """
    📊 Show statistics about the indexed codebase.
    """
    config = load_config(config_path)
    
    console.print(create_header())
    console.print()
    
    console.print(Panel(
        Align.center(Text("📊 Codebase Statistics", style="bold white")),
        style="on dark_blue",
        box=box.DOUBLE,
    ))
    console.print()
    
    panels = []
    
    # Vector store
    vector_store = ChromaStore(config=config)
    if vector_store.initialize():
        v_stats = vector_store.get_stats()
        
        table = Table(show_header=False, box=None)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="bold green", justify="right")
        
        table.add_row("Chunks", str(v_stats.get("total_chunks", 0)))
        table.add_row("Files", str(v_stats.get("unique_files", 0)))
        
        panels.append(Panel(table, title="[bold]🗄️ Vectors[/]", border_style="cyan"))
    
    # Graph
    graph_store = GraphStore(config=config)
    if graph_store.initialize():
        g_stats = graph_store.get_stats()
        
        table = Table(show_header=False, box=None)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="bold green", justify="right")
        
        table.add_row("Nodes", str(g_stats.get("total_files", 0)))
        table.add_row("Edges", str(g_stats.get("total_edges", 0)))
        
        panels.append(Panel(table, title="[bold]🔗 Graph[/]", border_style="yellow"))
    
    # Cache
    cache = EmbeddingCache()
    c_stats = cache.get_stats()
    
    table = Table(show_header=False, box=None)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold green", justify="right")
    
    table.add_row("Entries", str(c_stats.get("total_entries", 0)))
    table.add_row("Size", f"{c_stats.get('disk_usage_mb', 0)} MB")
    
    panels.append(Panel(table, title="[bold]💾 Cache[/]", border_style="magenta"))
    
    console.print(Columns(panels, equal=True))
    
    # Core modules
    if graph_store._initialized:
        core_modules = graph_store.find_core_modules(5)
        if core_modules:
            console.print()
            console.print("[bold cyan]🌟 Most Imported:[/]")
            for fp, count in core_modules:
                bar = "█" * min(count, 20)
                console.print(f"  [dim]{bar}[/] [green]{count:>3}[/] {fp}")


@app.command()
def clear(
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
):
    """
    🗑️ Clear all indexed data.
    """
    console.print(create_header())
    console.print()
    
    if not confirm:
        confirm = typer.confirm("⚠️  Clear all indexed data?")
    
    if not confirm:
        console.print("[yellow]Cancelled.[/]")
        raise typer.Exit(0)
    
    config = load_config(config_path)
    
    with console.status("[bold red]🗑️  Clearing...[/]"):
        ChromaStore(config=config).clear()
        GraphStore(config=config).clear()
        EmbeddingCache().clear()
    
    console.print(Panel("[bold green]✅ All data cleared![/]", border_style="green"))


def main():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()