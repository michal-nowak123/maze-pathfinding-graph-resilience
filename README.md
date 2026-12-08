# Maze Pathfinding & Graph Resilience Analysis

Python algorithmic project combining custom `A*` shortest-path search on 2D maze images with complex network vulnerability and fragmentation analysis.

## Components

### 1. Maze Pathfinding (`maze_astar.py`)
- Converts grayscale maze images into 2D grid graphs (`Pillow`, `NumPy`, `NetworkX`).
- Implements a custom `A*` pathfinding algorithm using a binary min-heap (`heapq`) with Manhattan and Euclidean heuristics.
- Benchmarks execution time and verifies path equivalence against `NetworkX`'s built-in `astar_path`, visualizing the path and local graph topology (`Matplotlib`).

### 2. Graph Resilience & Critical Nodes (`graph_resilience.py`)
- Loads undirected graphs from edge lists or adjacency lists and finds connected components via BFS.
- Computes betweenness centrality to identify top critical nodes and simulates network fragmentation after removing them.

## Tech Stack
- Python 3
- NetworkX, NumPy, Pillow, Matplotlib

## How to Run
```bash
pip install -r requirements.txt
python maze_astar.py
python graph_resilience.py
s
cat << 'EOF' > .gitignore
__pycache__/
*.py[cod]
*$py.class
venv/
.venv/
env/
.idea/
.vscode/
.DS_Store
.Rhistory
