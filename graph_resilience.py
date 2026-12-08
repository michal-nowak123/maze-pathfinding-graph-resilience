import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np



def load_from_edge_list(filepath):
    G = nx.Graph()
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                G.add_edge(parts[0], parts[1])
    return G


def load_from_adjacency_list(filepath):
    G = nx.Graph()
    with open(filepath, 'r') as f:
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

    sorted_nodes = sorted(betweenness.keys(), key=lambda n: betweenness[n], reverse=True)
    critical_nodes = sorted_nodes[:5]

    node_values = [betweenness[n] for n in G.nodes]
    node_sizes = [30 + v * 2000 for v in node_values]

    pos = nx.spring_layout(G, seed=42)

    G_after = G.copy()
    G_after.remove_nodes_from(critical_nodes)

    components_after = find_connected_components(G_after)
    max_comp_after_size = max((len(c) for c in components_after), default=0)
    num_components_after = len(components_after)

    color_map = plt.get_cmap('tab20', num_components_after)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    nx.draw_networkx_edges(G, pos, ax=ax1, alpha=0.3)
    nx.draw_networkx_nodes(G, pos, ax=ax1, node_size=node_sizes,
                           node_color=node_values, cmap=plt.cm.coolwarm,
                           edgecolors='gray', linewidths=0.5)
    ax1.set_title("Sieć przed awarią (wielkość węzła = Betweenness)")
    ax1.axis('off')

    nx.draw_networkx_edges(G_after, pos, ax=ax2, alpha=0.3)
    nx.draw_networkx_nodes(G_after, pos, ax=ax2, node_size=50,
                           node_color=node_colors_after,
                           edgecolors='gray', linewidths=0.5)
    ax2.set_title(f"Sieć po awarii (rozpad na {num_components_after} fragmentów)")
    ax2.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()