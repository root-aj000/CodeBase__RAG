"""
Codebase RAG - Advanced Command Line Interface

A powerful CLI with real-time progress, live statistics, and futuristic UI.
"""

import sys
import os
# Suppress HuggingFace warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import logging
import time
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
from .parser.manager import ParserManager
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


def create_header() -> Panel:
    """Create the stylized header."""
    header_text = """
             ________        ___                                           ________  ________  ________       
            |\   __  \      |\  \                                          |\   __  \|\   __  \|\   __  \      
            \ \  \|\  \     \ \  \        ____________  ____________       \ \  \|\  \ \  \|\  \ \  \|\  \     
             \ \   __  \  __ \ \  \      |\____________\\___________\       \ \  \\\  \ \  \\\  \ \  \\\  \    
              \ \  \ \  \|\  \\_\  \     \|____________\|____________|       \ \  \\\  \ \  \\\  \ \  \\\  \   
               \ \__\ \__\ \________\                                         \ \_______\ \_______\ \_______\  
                \|__|\|__|\|________|                                          \|_______|\|_______|\|_______| 

                
                """
    return Panel(
        Text(header_text),
        border_style="bright_white",
        box=box.DOUBLE,
        padding=(0, 0),
    )


def create_stats_panel(stats: dict) -> Panel:
    """Create live statistics panel."""
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white", justify="right")
    
    for key, value in stats.items():
        table.add_row(key, str(value))
    
    return Panel(
        table,
        title="[bold white] Live Statistics[/]",
        border_style="green",
        box=box.ROUNDED,
    )


def create_activity_panel(activities: List[str], max_items: int = 8) -> Panel:
    """Create live activity log panel."""
    recent = activities[-max_items:] if activities else ["Waiting..."]
    
    text = Text()
    for i, activity in enumerate(recent):
        style = "dim" if i < len(recent) - 1 else "bold white"
        prefix = "  " if i < len(recent) - 1 else "▸ "
        text.append(f"{prefix}{activity}\n", style=style)
    
    return Panel(
        text,
        title="[bold white]📋 Activity Log[/]",
        border_style="yellow",
        box=box.ROUNDED,
    )


def create_file_tree(files: List[str], max_files: int = 10) -> Panel:
    """Create file tree visualization."""
    tree = Tree("📁 [bold cyan]Processing[/]")
    
    recent = files[-max_files:] if files else []
    for f in recent:
        tree.add(f"[dim]📄 {f}[/]")
    
    return Panel(
        tree,
        title="[bold white]📂 Recent Files[/]",
        border_style="magenta",
        box=box.ROUNDED,
    )


class LiveIndexer:
    """Real-time indexer with live UI updates."""
    
    def __init__(self, config):
        self.config = config
        self.stats = {
            "Files Scanned": 0,
            "Files Parsed": 0,
            "Symbols Found": 0,
            "Chunks Created": 0,
            "Embeddings Generated": 0,
            "Dependencies Mapped": 0,
        }
        self.activities = []
        self.recent_files = []
        self.current_phase = "Initializing"
        self.start_time = None
    
    def log_activity(self, message: str):
        """Log an activity."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.activities.append(f"[{timestamp}] {message}")
    
    def create_dashboard(self, progress: Progress) -> Layout:
        """Create the live dashboard layout."""
        layout = Layout()
        
        # Header
        header = Panel(
            Align.center(Text(f"🚀 INDEXING: {self.config.codebase.path}", style="bold white")),
            style="on dark_red",
            box=box.DOUBLE,
        )
        
        # Stats panel
        stats_panel = create_stats_panel(self.stats)
        
        # Activity panel
        activity_panel = create_activity_panel(self.activities)
        
        # File tree
        file_panel = create_file_tree(self.recent_files)
        
        # Phase indicator
        phase_text = Text()
        phases = ["Scanning", "Parsing", "Extracting", "Chunking", "Embedding", "Graphing", "Storing"]
        for i, phase in enumerate(phases):
            if phase == self.current_phase:
                phase_text.append(f" ● {phase} ", style="bold green on dark_green")
            elif phases.index(self.current_phase) > i if self.current_phase in phases else False:
                phase_text.append(f" ✓ {phase} ", style="dim green")
            else:
                phase_text.append(f" ○ {phase} ", style="dim")
        
        phase_panel = Panel(
            Align.center(phase_text),
            title="[bold white]Pipeline Progress[/]",
            border_style="cyan",
            box=box.ROUNDED,
        )
        
        # Progress panel
        progress_panel = Panel(
            progress,
            title="[bold white]⏳ Progress[/]",
            border_style="cyan",
            box=box.ROUNDED,
        )
        
        # Elapsed time
        if self.start_time:
            elapsed = time.time() - self.start_time
            elapsed_str = f"{int(elapsed // 60)}m {int(elapsed % 60)}s"
        else:
            elapsed_str = "0s"
        
        time_panel = Panel(
            Align.center(Text(f"⏱️  {elapsed_str}", style="bold cyan")),
            box=box.ROUNDED,
            border_style="cyan",
        )
        
        # Build layout
        layout.split_column(
            Layout(header, size=3),
            Layout(phase_panel, size=3),
            Layout(name="main"),
            Layout(progress_panel, size=15),   #chnage size from 10 to 12
            # Layout(time_panel, size=3), # added this 
        )
        
        layout["main"].split_row(
            Layout(stats_panel),
            Layout(activity_panel),
            Layout(file_panel),
        )
        
        return layout
    
    def run(self, path: str, force: bool = False):
        """Run the indexing with live UI."""
        self.start_time = time.time()
        self.config.codebase.path = path
        
        codebase_path = Path(path)
        if not codebase_path.exists():
            console.print(f"[red]❌ Error: Path does not exist: {path}[/red]")
            raise typer.Exit(1)
        
        # Create progress bars
        progress = Progress(
            SpinnerColumn(spinner_name="dots12", style="cyan"),
            TextColumn("[bold blue]{task.description}[/]"),
            BarColumn(bar_width=40, style="cyan", complete_style="green", finished_style="bright_green"),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            expand=True,
        )
        
        with Live(self.create_dashboard(progress), console=console, refresh_per_second=10) as live:
            # Phase 1: Scan and find files
            self.current_phase = "Scanning"
            self.log_activity("Scanning directory for TypeScript/JavaScript files...")
            live.update(self.create_dashboard(progress))
            
            parser = ParserManager(base_path=path)
            
            # Get file list first
            all_files = []
            exclude_dirs = set(self.config.codebase.exclude_dirs)
            extensions = set(self.config.codebase.extensions)
            
            for root, dirs, files in os.walk(codebase_path):
                dirs[:] = [d for d in dirs if d not in exclude_dirs]
                for file in files:
                    if any(file.endswith(ext) for ext in extensions):
                        all_files.append(os.path.join(root, file))
            
            total_files = len(all_files)
            self.stats["Files Scanned"] = total_files
            self.log_activity(f"Found {total_files} files to process")
            live.update(self.create_dashboard(progress))
            
            if total_files == 0:
                self.log_activity("No TypeScript/JavaScript files found!")
                return
            
            # Phase 2: Parse files
            self.current_phase = "Parsing"
            self.log_activity("Parsing source files with tree-sitter...")
            
            parse_task = progress.add_task("[cyan]Parsing files", total=total_files)
            parsed_files = []
            
            for i, file_path in enumerate(all_files):
                rel_path = os.path.relpath(file_path, path)
                self.recent_files.append(rel_path[:50])
                
                parsed = parser.parse_file(file_path)
                if parsed:
                    parsed_files.append(parsed)
                    self.stats["Files Parsed"] = len(parsed_files)
                
                progress.update(parse_task, completed=i + 1)
                
                if i % 50 == 0:  # Update dashboard every 50 files
                    live.update(self.create_dashboard(progress))
            
            progress.update(parse_task, completed=total_files)
            self.log_activity(f"✓ Parsed {len(parsed_files)} files successfully")
            live.update(self.create_dashboard(progress))
            
            # Phase 3: Extract symbols
            self.current_phase = "Extracting"
            self.log_activity("Extracting functions, classes, and symbols...")
            
            extract_task = progress.add_task("[yellow]Extracting symbols", total=len(parsed_files))
            extractor = SymbolExtractor()
            all_symbols = []
            
            for i, parsed in enumerate(parsed_files):
                symbols = extractor.extract_from_parsed_file(parsed)
                all_symbols.extend(symbols)
                self.stats["Symbols Found"] = len(all_symbols)
                progress.update(extract_task, completed=i + 1)
                
                if i % 100 == 0:
                    live.update(self.create_dashboard(progress))
            
            self.log_activity(f"✓ Extracted {len(all_symbols)} symbols")
            live.update(self.create_dashboard(progress))
            
            # Phase 4: Create chunks (with real-time progress)
            self.current_phase = "Chunking"
            self.log_activity("Creating semantic code chunks...")
            
            chunk_task = progress.add_task("[magenta]Creating chunks", total=len(parsed_files))
            chunker = CodeChunker(config=self.config)
            
            all_chunks = []
            for current, total, chunks in chunker.chunk_all_with_progress(parsed_files, all_symbols):
                all_chunks = chunks
                self.stats["Chunks Created"] = len(chunks)
                progress.update(chunk_task, completed=current)
                live.update(self.create_dashboard(progress))
            
            self.log_activity(f"✓ Created {len(all_chunks)} chunks")
            live.update(self.create_dashboard(progress))
            
            # Phase 5: Build dependency graph
            self.current_phase = "Graphing"
            self.log_activity("Building dependency graph...")
            
            graph_task = progress.add_task("[blue]Building graph", total=100)
            graph_store = GraphStore(config=self.config)
            graph_store.initialize()
            
            progress.update(graph_task, completed=50)
            live.update(self.create_dashboard(progress))
            
            graph_store.build_from_parsed_files(parsed_files)
            graph_stats = graph_store.get_stats()
            self.stats["Dependencies Mapped"] = graph_stats.get("total_edges", 0)
            
            progress.update(graph_task, completed=100)
            self.log_activity(f"✓ Mapped {graph_stats.get('total_edges', 0)} dependencies")
            live.update(self.create_dashboard(progress))
            
            # Phase 6: Generate embeddings
            self.current_phase = "Embedding"
            self.log_activity("Loading CodeBERT model...")
            
            embedder = CodeBERTEmbedder(config=self.config)
            if not embedder.initialize():
                self.log_activity("❌ Failed to initialize embedding model!")
                raise typer.Exit(1)
            
            self.log_activity("Generating embeddings (this may take a while)...")
            
            embed_task = progress.add_task("[green]Generating embeddings", total=len(all_chunks))
            all_embeddings = []
            batch_size = self.config.embeddings.batch_size
            
            for i in range(0, len(all_chunks), batch_size):
                batch = all_chunks[i:i + batch_size]
                texts = [chunk.full_content for chunk in batch]
                
                embeddings = embedder.embed_texts(texts)
                if embeddings is not None:
                    all_embeddings.extend(embeddings)
                
                self.stats["Embeddings Generated"] = len(all_embeddings)
                progress.update(embed_task, completed=min(i + batch_size, len(all_chunks)))
                live.update(self.create_dashboard(progress))
            
            self.log_activity(f"✓ Generated {len(all_embeddings)} embeddings")
            live.update(self.create_dashboard(progress))
            
            # Phase 7: Store in ChromaDB
            self.current_phase = "Storing"
            self.log_activity("Storing in vector database...")
            
            store_task = progress.add_task("[red]Storing vectors", total=100)
            vector_store = ChromaStore(config=self.config)
            
            if force:
                vector_store.clear()
            
            progress.update(store_task, completed=50)
            live.update(self.create_dashboard(progress))
            
            added = vector_store.add_chunks(all_chunks, all_embeddings)
            
            progress.update(store_task, completed=100)
            self.log_activity(f"✓ Stored {added} chunks in ChromaDB")
            live.update(self.create_dashboard(progress))
            
            # Cleanup
            embedder.cleanup()
            
            # Final stats
            elapsed = time.time() - self.start_time
            self.log_activity(f"🎉 Indexing complete in {int(elapsed // 60)}m {int(elapsed % 60)}s!")
            live.update(self.create_dashboard(progress))
            time.sleep(1)  # Show final state
        
        # Print summary
        console.print()
        summary_table = Table(
            title="✅ Indexing Summary",
            box=box.DOUBLE_EDGE,
            border_style="green",
            title_style="bold green",
        )
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="bold white", justify="right")
        
        summary_table.add_row("Total Files", str(self.stats["Files Parsed"]))
        summary_table.add_row("Symbols Extracted", str(self.stats["Symbols Found"]))
        summary_table.add_row("Chunks Indexed", str(self.stats["Chunks Created"]))
        summary_table.add_row("Dependencies", str(self.stats["Dependencies Mapped"]))
        summary_table.add_row("Time Elapsed", f"{int(elapsed // 60)}m {int(elapsed % 60)}s")
        
        console.print(Align.center(summary_table))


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
    console.print(create_header())
    console.print()
    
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
    
    # Stylized search header
    search_header = Panel(
        Align.center(Text(f"🔎 Searching: \"{query}\"", style="bold white")),
        style="on dark_blue",
        box=box.DOUBLE,
    )
    console.print(search_header)
    console.print()
    
    with console.status("[bold cyan]⚡ Searching vector database...[/]", spinner="dots12"):
        search_engine = SearchEngine(config=config)
        results = search_engine.search(
            query=query,
            top_k=top_k,
            strategy=strategy,
        )
    
    if not results:
        console.print(Panel("[yellow]No results found.[/]", border_style="yellow"))
        raise typer.Exit(0)
    
    # Results table with modern styling
    table = Table(
        title=f"📊 Found {len(results)} Results",
        show_header=True,
        header_style="bold white on dark_blue",
        box=box.ROUNDED,
        border_style="cyan",
        title_style="bold cyan",
        row_styles=["", "dim"],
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
        "[dim]💡 Tip: Use[/] [bold cyan]query[/] [dim]command to generate LLM context file[/]",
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
    
    Creates a markdown or JSON file with relevant code that can be directly
    provided to an LLM for code understanding and modification tasks.
    """
    config = load_config(config_path)
    
    header = Panel(
        Align.center(Text(f"📄 Generating Context", style="bold white")),
        subtitle=f"[dim]{query[:60]}...[/]" if len(query) > 60 else f"[dim]{query}[/]",
        style="on dark_blue",
        box=box.DOUBLE,
    )
    console.print(header)
    console.print()
    
    with console.status("[bold cyan]⚡ Searching and formatting...[/]", spinner="dots12"):
        search_engine = SearchEngine(config=config)
        results = search_engine.search(query=query, top_k=top_k)
        
        exporter = Exporter(config=config)
        exported_path = exporter.export(
            query=query,
            results=results,
            output_path=output,
            format=format,
        )
    
    # Success panel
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
    
    # Preview
    if results and format == "markdown":
        console.print()
        console.print("[bold]Preview of first result:[/]")
        code = results[0].content[:600] + "..." if len(results[0].content) > 600 else results[0].content
        console.print(Syntax(code, "typescript", theme="monokai", line_numbers=True, word_wrap=True))


@app.command()
def deps(
    file_path: str = typer.Argument(..., help="File path to analyze"),
    depth: int = typer.Option(2, "--depth", "-d", help="Dependency depth"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
):
    """
    🔗 Show dependencies for a file.
    
    Displays what files the given file imports and what files import it.
    """
    config = load_config(config_path)
    
    console.print(Panel(
        Align.center(Text(f"🔗 Analyzing: {file_path}", style="bold white")),
        style="on dark_blue",
        box=box.DOUBLE,
    ))
    console.print()
    
    graph_store = GraphStore(config=config)
    graph_store.initialize()
    
    # Imports table
    deps = graph_store.get_dependencies(file_path, depth=depth)
    
    if deps:
        table = Table(
            title="⬇️ Imports (Dependencies)",
            show_header=True,
            header_style="bold white on dark_green",
            box=box.ROUNDED,
            border_style="green",
        )
        table.add_column("File", style="cyan")
        table.add_column("Import Source", style="yellow")
        table.add_column("Depth", style="dim", justify="center")
        
        for dep in deps:
            table.add_row(dep["target"], dep.get("import_source", ""), str(dep["depth"]))
        
        console.print(table)
    else:
        console.print(Panel("[dim]No imports found[/]", border_style="dim"))
    
    console.print()
    
    # Dependents table
    dependents = graph_store.get_dependents(file_path, depth=depth)
    
    if dependents:
        table = Table(
            title="⬆️ Imported By (Dependents)",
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
    
    # Importance metrics
    console.print()
    importance = graph_store.get_file_importance(file_path)
    
    metrics = Table(show_header=False, box=box.ROUNDED, border_style="magenta")
    metrics.add_column("Metric", style="cyan")
    metrics.add_column("Value", style="bold white", justify="right")
    
    metrics.add_row("In-degree (imported by)", str(importance["in_degree"]))
    metrics.add_row("Out-degree (imports)", str(importance["out_degree"]))
    metrics.add_row("Centrality Score", f"{importance['centrality']:.6f}")
    
    if importance.get("is_hub"):
        metrics.add_row("Status", "[bold yellow]⭐ Hub File[/]")
    
    console.print(Panel(metrics, title="[bold]📊 Importance Metrics[/]", border_style="magenta"))


@app.command()
def stats(
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
):
    """
    📊 Show statistics about the indexed codebase.
    """
    config = load_config(config_path)
    
    console.print(Panel(
        Align.center(Text("📊 Codebase RAG Statistics", style="bold white")),
        style="on dark_blue",
        box=box.DOUBLE,
    ))
    console.print()
    
    # Create stats tables side by side
    panels = []
    
    # Vector store stats
    vector_store = ChromaStore(config=config)
    if vector_store.initialize():
        v_stats = vector_store.get_stats()
        
        table = Table(show_header=False, box=None)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="bold green", justify="right")
        
        table.add_row("Chunks", str(v_stats.get("total_chunks", 0)))
        table.add_row("Files", str(v_stats.get("unique_files", 0)))
        
        panels.append(Panel(table, title="[bold]🗄️ Vector Store[/]", border_style="cyan"))
    
    # Graph stats
    graph_store = GraphStore(config=config)
    if graph_store.initialize():
        g_stats = graph_store.get_stats()
        
        table = Table(show_header=False, box=None)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="bold green", justify="right")
        
        table.add_row("Nodes", str(g_stats.get("total_files", 0)))
        table.add_row("Edges", str(g_stats.get("total_edges", 0)))
        table.add_row("Entry Points", str(g_stats.get("entry_points", 0)))
        
        panels.append(Panel(table, title="[bold]🔗 Dependency Graph[/]", border_style="yellow"))
    
    # Cache stats
    cache = EmbeddingCache()
    c_stats = cache.get_stats()
    
    table = Table(show_header=False, box=None)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold green", justify="right")
    
    table.add_row("Entries", str(c_stats.get("total_entries", 0)))
    table.add_row("Disk", f"{c_stats.get('disk_usage_mb', 0)} MB")
    
    panels.append(Panel(table, title="[bold]💾 Cache[/]", border_style="magenta"))
    
    console.print(Columns(panels, equal=True))
    
    # Core modules
    if graph_store._initialized:
        core_modules = graph_store.find_core_modules(5)
        if core_modules:
            console.print()
            console.print("[bold cyan]🌟 Most Imported Files:[/]")
            for file_path, count in core_modules:
                bar = "█" * min(count, 20)
                console.print(f"  [dim]{bar}[/] [green]{count:>3}[/] {file_path}")


@app.command()
def clear(
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
):
    """
    🗑️ Clear all indexed data.
    """
    if not confirm:
        confirm = typer.confirm("⚠️  Are you sure you want to clear all indexed data?")
    
    if not confirm:
        console.print("[yellow]Cancelled.[/]")
        raise typer.Exit(0)
    
    config = load_config(config_path)
    
    with console.status("[bold red]🗑️  Clearing data...[/]"):
        ChromaStore(config=config).clear()
        GraphStore(config=config).clear()
        EmbeddingCache().clear()
    
    console.print(Panel("[bold green]✅ All data cleared![/]", border_style="green"))


def main():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
