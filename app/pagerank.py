def build_purchase_graph(dataframe):

    graph = {}
    for row in dataframe[["user_id", "product_id"]].itertuples(index=False):
        user = f"user:{row.user_id}"
        product = f"product:{row.product_id}"

        graph.setdefault(user, {})
        graph.setdefault(product, {})

        graph[user][product] = graph[user].get(product, 0) + 1
        graph[product][user] = graph[product].get(user, 0) + 1

    return graph


def pagerank(graph, damping=0.85, iterations=30, tolerance=1e-8):

    vertices = list(graph)
    count = len(vertices)
    if count == 0:
        return {}

    scores = {vertex: 1.0 / count for vertex in vertices}
    outgoing_weights = {
        vertex: sum(graph[vertex].values())
        for vertex in vertices
    }

    incoming = {vertex: [] for vertex in vertices}
    for source, neighbors in graph.items():
        for target, weight in neighbors.items():
            incoming[target].append((source, weight))

    for _ in range(iterations):
        dangling_sum = sum(
            scores[vertex] for vertex in vertices
            if outgoing_weights[vertex] == 0
        )
        new_scores = {}
        for vertex in vertices:
            incoming_score = 0.0
            for source, edge_weight in incoming[vertex]:
                total_weight = outgoing_weights[source]
                if total_weight > 0:
                    incoming_score += scores[source] * edge_weight / total_weight
            new_scores[vertex] = (
                (1.0 - damping) / count
                + damping * (incoming_score + dangling_sum / count)
            )

        difference = sum(abs(new_scores[v] - scores[v]) for v in vertices)
        scores = new_scores
        if difference < tolerance:
            break

    return scores
