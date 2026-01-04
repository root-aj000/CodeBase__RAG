"""
Graph storage for dependency relationships.
Uses NetworkX for graph operations with JSON persistence.
"""

import json
import logging
from typing import List, Dict, Any, Optional, Set, Tuple
from pathlib import Path
from collections import defaultdict

import networkx as nx

from ..config import get_config
from ..parser.models import ParsedFile

logger = logging.getLogger(__name__)


class GraphStore:
    """
    Graph storage for file and symbol dependencies.
    
    Features:
    - Import/export relationship tracking
    - Dependency traversal (upstream/downstream)
    - JSON persistence
    - Subgraph extraction
    """
    
    def __init__(self, config=None):
        """Initialize the graph store."""
        self.config = config or get_config()
        persist_dir = Path(self.config.storage.persist_directory)
        self.graph_path = persist_dir / "dependency_graph.json"
        
        # Main dependency graph (file -> file)
        self.file_graph: nx.DiGraph = nx.DiGraph()
        
        # Symbol-level graph (file:symbol -> file:symbol)
        self.symbol_graph: nx.DiGraph = nx.DiGraph()
        
        # File metadata
        self.file_metadata: Dict[str, Dict[str, Any]] = {}
        
        self._initialized = False
    
    def initialize(self) -> bool:
        """Initialize the graph store, loading from disk if available."""
        if self._initialized:
            return True
        
        try:
            self.graph_path.parent.mkdir(parents=True, exist_ok=True)
            
            if self.graph_path.exists():
                self._load()
            
            self._initialized = True
            logger.info(f"Graph store initialized with {self.file_graph.number_of_nodes()} files")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize graph store: {e}")
            return False
    
    def build_from_parsed_files(self, parsed_files: List[ParsedFile]) -> None:
        """
        Build dependency graph from parsed files.
        
        Args:
            parsed_files: List of ParsedFile objects
        """
        if not self._initialized:
            self.initialize()
        
        # Clear existing graph
        self.file_graph.clear()
        self.symbol_graph.clear()
        self.file_metadata.clear()
        
        # Build file path index for import resolution
        file_index = {}
        for parsed in parsed_files:
            # Index by various path formats
            rel_path = parsed.relative_path
            file_index[rel_path] = parsed
            
            # Without extension
            base_path = self._remove_extension(rel_path)
            file_index[base_path] = parsed
            
            # Index file for bare imports
            if "/" in rel_path:
                file_name = rel_path.rsplit("/", 1)[-1]
                base_name = self._remove_extension(file_name)
                # Only add if not ambiguous
                if base_name not in file_index:
                    file_index[base_name] = parsed
        
        # Add nodes for all files
        for parsed in parsed_files:
            self.file_graph.add_node(
                parsed.relative_path,
                file_path=parsed.file_path,
                language=parsed.language,
            )
            
            self.file_metadata[parsed.relative_path] = {
                "file_path": parsed.file_path,
                "language": parsed.language,
                "imports_count": len(parsed.imports),
                "exports_count": len(parsed.exports),
                "functions_count": len(parsed.functions),
                "classes_count": len(parsed.classes),
            }
        
        # Build edges from imports
        for parsed in parsed_files:
            source_path = parsed.relative_path
            source_dir = str(Path(source_path).parent).replace("\\", "/")
            
            for imp in parsed.imports:
                target = imp.get("source", "")
                if not target:
                    continue
                
                # Skip external packages
                if not target.startswith(".") and not target.startswith("/"):
                    continue
                
                # Resolve relative import
                resolved = self._resolve_import(target, source_dir, file_index)
                
                if resolved and resolved in [p.relative_path for p in parsed_files]:
                    self.file_graph.add_edge(
                        source_path,
                        resolved,
                        import_source=target,
                        specifiers=imp.get("specifiers", []),
                    )
        
        logger.info(
            f"Built dependency graph: {self.file_graph.number_of_nodes()} nodes, "
            f"{self.file_graph.number_of_edges()} edges"
        )
        
        # Save to disk
        self.save()
    
    def _remove_extension(self, path: str) -> str:
        """Remove TypeScript/JavaScript extensions from path."""
        for ext in [".tsx", ".ts", ".jsx", ".js"]:
            if path.endswith(ext):
                return path[:-len(ext)]
        return path
    
    def _resolve_import(
        self, 
        import_source: str, 
        source_dir: str, 
        file_index: Dict[str, ParsedFile]
    ) -> Optional[str]:
        """Resolve an import path to a file in the index."""
        if import_source.startswith("."):
            # Relative import
            if source_dir == ".":
                full_path = import_source
            else:
                full_path = f"{source_dir}/{import_source}"
            
            # Normalize path
            parts = full_path.split("/")
            normalized = []
            for part in parts:
                if part == "..":
                    if normalized:
                        normalized.pop()
                elif part != "." and part:
                    normalized.append(part)
            
            resolved = "/".join(normalized)
        else:
            resolved = import_source
        
        # Try to find in index with various extensions
        for ext in ["", ".ts", ".tsx", ".js", ".jsx", "/index.ts", "/index.tsx", "/index.js", "/index.jsx"]:
            check_path = resolved + ext
            if check_path in file_index:
                return file_index[check_path].relative_path
        
        # Try base path
        if resolved in file_index:
            return file_index[resolved].relative_path
        
        return None
    
    def get_dependencies(self, file_path: str, depth: int = 1) -> List[Dict[str, Any]]:
        """
        Get files that the given file imports (dependencies).
        
        Args:
            file_path: Relative path of the file
            depth: How many levels deep to traverse
            
        Returns:
            List of dependency info dicts
        """
        if not self._initialized:
            self.initialize()
        
        # Normalize path
        file_path = file_path.replace("\\", "/")
        
        if file_path not in self.file_graph:
            return []
        
        deps = []
        visited = set()
        
        def traverse(node: str, current_depth: int):
            if current_depth > depth or node in visited:
                return
            visited.add(node)
            
            for successor in self.file_graph.successors(node):
                edge_data = self.file_graph.get_edge_data(node, successor) or {}
                deps.append({
                    "source": node,
                    "target": successor,
                    "depth": current_depth,
                    "import_source": edge_data.get("import_source", ""),
                    "metadata": self.file_metadata.get(successor, {}),
                })
                traverse(successor, current_depth + 1)
        
        traverse(file_path, 1)
        return deps
    
    def get_dependents(self, file_path: str, depth: int = 1) -> List[Dict[str, Any]]:
        """
        Get files that import the given file (dependents/reverse dependencies).
        
        Args:
            file_path: Relative path of the file
            depth: How many levels deep to traverse
            
        Returns:
            List of dependent info dicts
        """
        if not self._initialized:
            self.initialize()
        
        file_path = file_path.replace("\\", "/")
        
        if file_path not in self.file_graph:
            return []
        
        deps = []
        visited = set()
        
        def traverse(node: str, current_depth: int):
            if current_depth > depth or node in visited:
                return
            visited.add(node)
            
            for predecessor in self.file_graph.predecessors(node):
                edge_data = self.file_graph.get_edge_data(predecessor, node) or {}
                deps.append({
                    "source": predecessor,
                    "target": node,
                    "depth": current_depth,
                    "import_source": edge_data.get("import_source", ""),
                    "metadata": self.file_metadata.get(predecessor, {}),
                })
                traverse(predecessor, current_depth + 1)
        
        traverse(file_path, 1)
        return deps
    
    def get_related_files(
        self, 
        file_paths: List[str], 
        max_depth: int = 2
    ) -> List[str]:
        """
        Get all files related to the given files (both dependencies and dependents).
        
        Args:
            file_paths: List of file paths to start from
            max_depth: Maximum traversal depth
            
        Returns:
            List of all related file paths
        """
        if not self._initialized:
            self.initialize()
        
        related = set()
        
        for fp in file_paths:
            fp = fp.replace("\\", "/")
            
            # Get dependencies
            for dep in self.get_dependencies(fp, max_depth):
                related.add(dep["target"])
            
            # Get dependents
            for dep in self.get_dependents(fp, max_depth):
                related.add(dep["source"])
        
        # Add original files
        related.update(file_paths)
        
        return sorted(list(related))
    
    def get_file_importance(self, file_path: str) -> Dict[str, Any]:
        """
        Calculate importance metrics for a file.
        
        Returns:
            Dict with importance metrics
        """
        if not self._initialized:
            self.initialize()
        
        file_path = file_path.replace("\\", "/")
        
        if file_path not in self.file_graph:
            return {"in_degree": 0, "out_degree": 0, "centrality": 0}
        
        in_degree = self.file_graph.in_degree(file_path)
        out_degree = self.file_graph.out_degree(file_path)
        
        # PageRank as centrality measure
        try:
            pagerank = nx.pagerank(self.file_graph)
            centrality = pagerank.get(file_path, 0)
        except:
            centrality = 0
        
        return {
            "in_degree": in_degree,  # Number of files that import this
            "out_degree": out_degree,  # Number of files this imports
            "centrality": round(centrality, 6),
            "is_hub": in_degree > 5,  # Many files depend on this
            "is_leaf": out_degree == 0 and in_degree > 0,  # Imported but imports nothing
        }
    
    def find_entry_points(self) -> List[str]:
        """Find likely entry points (files with no incoming edges but outgoing edges)."""
        if not self._initialized:
            self.initialize()
        
        entry_points = []
        for node in self.file_graph.nodes():
            in_degree = self.file_graph.in_degree(node)
            out_degree = self.file_graph.out_degree(node)
            
            if in_degree == 0 and out_degree > 0:
                entry_points.append(node)
        
        return sorted(entry_points)
    
    def find_core_modules(self, top_n: int = 10) -> List[Tuple[str, int]]:
        """Find core modules (most imported files)."""
        if not self._initialized:
            self.initialize()
        
        in_degrees = [(node, self.file_graph.in_degree(node)) 
                      for node in self.file_graph.nodes()]
        
        # Sort by in-degree
        in_degrees.sort(key=lambda x: x[1], reverse=True)
        
        return in_degrees[:top_n]
    
    def save(self) -> None:
        """Save graph to disk."""
        try:
            data = {
                "file_graph": nx.node_link_data(self.file_graph),
                "file_metadata": self.file_metadata,
            }
            
            with open(self.graph_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            
            logger.info(f"Graph saved to {self.graph_path}")
            
        except Exception as e:
            logger.error(f"Failed to save graph: {e}")
    
    def _load(self) -> None:
        """Load graph from disk."""
        try:
            with open(self.graph_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            self.file_graph = nx.node_link_graph(data.get("file_graph", {}))
            self.file_metadata = data.get("file_metadata", {})
            
            logger.info(f"Graph loaded from {self.graph_path}")
            
        except Exception as e:
            logger.error(f"Failed to load graph: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get graph statistics."""
        if not self._initialized:
            self.initialize()
        
        return {
            "total_files": self.file_graph.number_of_nodes(),
            "total_edges": self.file_graph.number_of_edges(),
            "entry_points": len(self.find_entry_points()),
            "isolated_files": len([n for n in self.file_graph.nodes() 
                                  if self.file_graph.degree(n) == 0]),
        }
    
    def clear(self) -> None:
        """Clear the graph."""
        self.file_graph.clear()
        self.symbol_graph.clear()
        self.file_metadata.clear()
        
        if self.graph_path.exists():
            self.graph_path.unlink()
        
        logger.info("Graph cleared")
