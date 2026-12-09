import heapq
import itertools
import math
import time

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image


def load_maze_image(filepath):
    img = Image.open(filepath).convert("L")
    grid = np.array(img) > 128
    return grid


def build_grid_graph(grid):
    G = nx.Graph()
    rows, cols = grid.shape

    for y in range(rows):
        for x in range(cols):
            if grid[y, x]:
                G.add_node((x, y))

    for x, y in G.nodes:
        neighbors = [(x + 1, y, 1.0), (x - 1, y, 1.0), (x, y + 1, 1.0), (x, y - 1, 1.0)]

        for nx_coord, ny_coord, weight in neighbors:
            if (
                0 <= ny_coord < rows
                and 0 <= nx_coord < cols
                and grid[ny_coord, nx_coord]
            ):
                G.add_edge((x, y), (nx_coord, ny_coord), weight=weight)

    return G


def heuristic_manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def heuristic_euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def custom_astar(graph, start, goal, heuristic_func):
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}

    g_score = {node: float("inf") for node in graph.nodes}
    g_score[start] = 0

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for neighbor in graph.neighbors(current):
            weight = graph[current][neighbor].get("weight", 1.0)
            tentative_g_score = g_score[current] + weight

            if tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score = tentative_g_score + heuristic_func(neighbor, goal)
                heapq.heappush(open_set, (f_score, neighbor))

    return None


def visualize(grid, G, path, path_nx):
    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

    ax1.imshow(grid, cmap="gray")
    ax1.set_title(f"Oryginalny labirynt i najkrótsza ścieżka: {filename}")

    if path:
        path_x = [p[0] for p in path]
        path_y = [p[1] for p in path]
        ax1.plot(path_x, path_y, color="red", linewidth=2, label="Custom A*")
        ax1.legend()

    if path:
        center_idx = len(path) // 2
        cx, cy = path[center_idx]

        window_size = 10
        sub_nodes = [
            n
            for n in G.nodes
            if cx - window_size <= n[0] <= cx + window_size
            and cy - window_size <= n[1] <= cy + window_size
        ]
        sub_G = G.subgraph(sub_nodes)

        pos = {n: (n[0], -n[1]) for n in sub_G.nodes}

        nx.draw_networkx_edges(sub_G, pos, ax=ax2, alpha=0.5, edge_color="gray")
        nx.draw_networkx_nodes(sub_G, pos, ax=ax2, node_size=20, node_color="blue")

        sub_path = [p for p in path if p in sub_nodes]
        if len(sub_path) > 1:
            path_edges = list(itertools.pairwise(sub_path))
            nx.draw_networkx_edges(
                sub_G, pos, edgelist=path_edges, ax=ax2, edge_color="red", width=2
            )

        ax2.set_title(f"Lokalna topologia grafu (okolice ({cx}, {cy}))")
        ax2.axis("equal")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    filenames = ["labirynt_100x100_A.png", "labirynt_100x100_B.png"]

    for filename in filenames:
        print(f"\n{'=' * 50}")
        print(f"Analiza labiryntu: {filename}")
        print(f"{'=' * 50}")

        try:
            print("Wczytywanie obrazu i budowanie grafu...")
            grid = load_maze_image(filename)
        except FileNotFoundError:
            print(
                f"Błąd: Nie znaleziono pliku '{filename}'. Upewnij się, że jest w tym samym folderze."
            )
            continue  # Przechodzi do następnego pliku na liście

        G = build_grid_graph(grid)

        white_pixels = list(G.nodes)
        if not white_pixels:
            print("Brak białych pikseli na obrazie (brak możliwej ścieżki).")
            continue

        start_node = min(white_pixels, key=lambda p: p[0] + p[1])
        end_node = max(white_pixels, key=lambda p: p[0] + p[1])

        print(f"Start: {start_node}, Koniec: {end_node}")
        print("-" * 50)

        start_time_custom = time.time()
        path_custom = custom_astar(G, start_node, end_node, heuristic_manhattan)
        end_time_custom = time.time()

        try:
            start_time_nx = time.time()
            path_nx = nx.astar_path(
                G, start_node, end_node, heuristic=heuristic_manhattan, weight="weight"
            )
            end_time_nx = time.time()

            print(
                f"Czy własna implementacja i wbudowana z NetworkX są zgodne? {path_custom == path_nx}"
            )
        except nx.NetworkXNoPath:
            print("NetworkX nie znalazł ścieżki.")
            path_nx = None
            end_time_nx = time.time()

        print(
            f"Czas wykonania (własny A*):   {end_time_custom - start_time_custom:.4f} s"
        )
        print(f"Czas wykonania (NetworkX A*): {end_time_nx - start_time_nx:.4f} s")
        print("-" * 50)

        visualize(grid, G, path_custom, path_nx)


def load_from_edge_list(filepath):
    G = nx.Graph()
    with open(filepath, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                G.add_edge(parts[0], parts[1])
    return G


def load_from_adjacency_list(filepath):
    G = nx.Graph()
    with open(filepath, "r") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                node = parts[0]
                G.add_node(node)
                for neighbor in parts[1:]:
                    G.add_edge(node, neighbor)
    return G


def find_connected_components(graph):
    visited = set()
    components = []

    for node in graph.nodes:
        if node not in visited:
            component = set()
            queue = [node]
            visited.add(node)

            while queue:
                current = queue.pop(0)
                component.add(current)

                for neighbor in graph.neighbors(current):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)

            components.append(component)

    return components


def main():
    filepath = "graf1_lista_krawedzi.txt"

    G = load_from_edge_list(filepath)

    components_before = find_connected_components(G)
    max_comp_before_size = max((len(c) for c in components_before), default=0)

    betweenness = nx.betweenness_centrality(G)

    sorted_nodes = sorted(
        betweenness.keys(), key=lambda n: betweenness[n], reverse=True
    )
    critical_nodes = sorted_nodes[:5]

    node_values = [betweenness[n] for n in G.nodes]
    node_sizes = [30 + v * 2000 for v in node_values]

    pos = nx.spring_layout(G, seed=42)

    G_after = G.copy()
    G_after.remove_nodes_from(critical_nodes)

    components_after = find_connected_components(G_after)
    max_comp_after_size = max((len(c) for c in components_after), default=0)
    num_components_after = len(components_after)

    color_map = plt.get_cmap("tab20", num_components_after)
    node_colors_after = []

    comp_dict = {}
    for i, comp in enumerate(components_after):
        for node in comp:
            comp_dict[node] = i

    for node in G_after.nodes:
        node_colors_after.append(color_map(comp_dict[node]))

    print(f"Zidentyfikowane węzły krytyczne: {critical_nodes}")
    print(f"Największa spójna składowa przed awarią: {max_comp_before_size} węzłów.")
    print(f"Największa spójna składowa po awarii: {max_comp_after_size} węzłów.")
    print(f"Liczba spójnych składowych (fragmentów) po awarii: {num_components_after}")

    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    nx.draw_networkx_edges(G, pos, ax=ax1, alpha=0.3)
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax1,
        node_size=node_sizes,
        node_color=node_values,
        cmap=plt.cm.coolwarm,
        edgecolors="gray",
        linewidths=0.5,
    )
    ax1.set_title("Sieć przed awarią (wielkość węzła = Betweenness)")
    ax1.axis("off")

    nx.draw_networkx_edges(G_after, pos, ax=ax2, alpha=0.3)
    nx.draw_networkx_nodes(
        G_after,
        pos,
        ax=ax2,
        node_size=50,
        node_color=node_colors_after,
        edgecolors="gray",
        linewidths=0.5,
    )
    ax2.set_title(f"Sieć po awarii (rozpad na {num_components_after} fragmentów)")
    ax2.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
