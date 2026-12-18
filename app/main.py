from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.anomaly_detection import find_purchase_anomalies
from app.binary_heap import BinaryMaxHeap
from app.binary_search import binary_search_first
from app.bootstrap_analysis import analyze_user_spending
from app.data_loader import load_dataset
from app.hash_map import build_hash_index
from app.minhash_lsh import MinHashLSH, build_user_product_profiles
from app.pagerank import build_purchase_graph, pagerank
from app.segment_tree import SegmentTree


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "marketplace_purchases.csv"

app = FastAPI(
    title="Marketplace Purchases",
    description="Учебный проект: структуры данных и алгоритмы для анализа покупок.",
    version="2.0.0",
)
templates = Jinja2Templates(directory=BASE_DIR / "templates")


df = load_dataset(DATA_PATH)
df["created_at"] = pd.to_datetime(df["created_at"], errors="raise")

hash_index = build_hash_index(df["purchase_id"].tolist())
df_time = (
    df.assign(row_id=range(len(df)))
    .sort_values("created_at", kind="stable")
    .reset_index(drop=True)
)
created_at_values = df_time["created_at"].tolist()
segment_tree = SegmentTree(df_time["quantity"].astype(int).tolist())

purchase_graph = build_purchase_graph(df)
page_rank_scores = pagerank(purchase_graph)

# MinHash signatures and the LSH index are created once, on the first request.
_lsh_model = None
_anomaly_cache = None


def get_lsh_model():
    global _lsh_model
    if _lsh_model is None:
        profiles = build_user_product_profiles(df, min_products=2)
        _lsh_model = MinHashLSH(
            profiles,
            num_perm=128,
            band_width=4,
            seed=42,
        )
    return _lsh_model


def get_anomaly_results(top_k=10):
    global _anomaly_cache
    if _anomaly_cache is None:
        _anomaly_cache = find_purchase_anomalies(
            df,
            top_k=100,
            n_estimators=100,
            max_samples=256,
            contamination=0.01,
            random_state=42,
        )
    result = dict(_anomaly_cache)
    result["top"] = _anomaly_cache["top"][:top_k]
    return result


def base_context():
    return {
        "rows_count": len(df),
        "first_date": str(df_time["created_at"].min()),
        "last_date": str(df_time["created_at"].max()),
        "hash_stats": hash_index.stats(),
        "segment_tree_size": segment_tree.n,
        "message": None,
        "purchase": None,
        "range_result": None,
        "binary_search_result": None,
        "pagerank_result": None,
        "heap_result": None,
        "bootstrap_result": None,
        "similar_users_result": None,
        "anomaly_result": None,
    }


def purchase_to_dict(row, sorted_index=None):
    result = {
        "row_id": int(row["row_id"]) if "row_id" in row.index else None,
        "purchase_id": str(row["purchase_id"]),
        "user_id": str(row["user_id"]),
        "product_id": str(row["product_id"]),
        "quantity": int(row["quantity"]),
        "price": float(row["price"]),
        "category": str(row["category"]),
        "created_at": str(row["created_at"]),
    }
    if sorted_index is not None:
        result["sorted_index"] = int(sorted_index)
    return result


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context=base_context(),
    )


@app.get("/search", response_class=HTMLResponse)
def search_purchase(request: Request, purchase_id: str):
    row_id = hash_index.get(purchase_id)
    context = base_context()
    if row_id is None:
        context["message"] = f"Покупка {purchase_id} не найдена."
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context=context,
            status_code=404,
        )

    row = df.iloc[row_id]
    context["purchase"] = {
        "row_id": int(row_id),
        "purchase_id": str(row["purchase_id"]),
        "user_id": str(row["user_id"]),
        "product_id": str(row["product_id"]),
        "quantity": int(row["quantity"]),
        "price": float(row["price"]),
        "category": str(row["category"]),
        "created_at": str(row["created_at"]),
    }
    context["message"] = "Покупка найдена с помощью Hash Map."
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/binary-search", response_class=HTMLResponse)
def search_by_created_at(request: Request, created_at: str):
    target = pd.to_datetime(created_at, errors="coerce")
    if pd.isna(target):
        raise HTTPException(status_code=400, detail="Некорректная дата и время.")

    sorted_index = binary_search_first(created_at_values, target)
    context = base_context()
    if sorted_index is None:
        context["message"] = f"Покупки с датой и временем {created_at} не найдены."
        return templates.TemplateResponse(
            request=request, name="index.html", context=context, status_code=404
        )

    context["binary_search_result"] = purchase_to_dict(
        df_time.iloc[sorted_index], sorted_index=sorted_index
    )
    context["message"] = "Совпадение найдено бинарным поиском."
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/range", response_class=HTMLResponse)
def query_range(request: Request, left: int, right: int):
    if left < 0 or right < left or right >= segment_tree.n:
        raise HTTPException(
            status_code=400,
            detail=f"Индексы должны удовлетворять 0 <= left <= right < {segment_tree.n}",
        )

    result = segment_tree.query(left, right)
    context = base_context()
    context["range_result"] = {
        "left": left,
        "right": right,
        "purchases_count": right - left + 1,
        "quantity_sum": int(result),
        "first_created_at": str(df_time.iloc[left]["created_at"]),
        "last_created_at": str(df_time.iloc[right]["created_at"]),
    }
    context["message"] = "Диапазон обработан с помощью Segment Tree."
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.post("/update", response_class=HTMLResponse)
def update_quantity(request: Request, index: int = Form(...), quantity: int = Form(...)):
    if index < 0 or index >= segment_tree.n or quantity < 0:
        raise HTTPException(status_code=400, detail="Проверьте индекс и количество.")

    old_value = int(segment_tree.original_array[index])
    segment_tree.update(index, quantity)
    context = base_context()
    context["message"] = (
        f"Количество изменено: {old_value} → {quantity}. "
        "Изменение хранится в памяти до перезапуска."
    )
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/pagerank", response_class=HTMLResponse)
def show_pagerank(request: Request, top_k: int = 10):
    if top_k < 1 or top_k > 100:
        raise HTTPException(status_code=400, detail="top_k должен быть от 1 до 100")

    heap = BinaryMaxHeap()
    for vertex, score in page_rank_scores.items():
        heap.push((score, vertex))

    top_vertices = []
    for _ in range(min(top_k, len(heap))):
        score, vertex = heap.pop()
        top_vertices.append({
            "vertex": vertex,
            "score": float(score),
            "vertex_type": "Пользователь" if vertex.startswith("user:") else "Товар",
        })

    context = base_context()
    context.update({
        "message": "PageRank рассчитан, а top-k извлечён собственной Binary Max-Heap.",
        "pagerank_result": top_vertices,
        "graph_vertices": len(purchase_graph),
        "graph_edges": sum(len(edges) for edges in purchase_graph.values()),
        "heap_size": len(page_rank_scores),
    })
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/heap", response_class=HTMLResponse)
def show_heap(request: Request, top_k: int = 10):
    if top_k < 1 or top_k > 50:
        raise HTTPException(status_code=400, detail="top_k должен быть от 1 до 50")

    heap = BinaryMaxHeap()
    for row_id, row in df.iterrows():
        amount = float(row["price"]) * int(row["quantity"])
        heap.push((amount, int(row_id), str(row["purchase_id"])))

    top_purchases = []
    for _ in range(min(top_k, len(heap))):
        amount, row_id, purchase_id = heap.pop()
        row = df.iloc[row_id]
        top_purchases.append({
            "purchase_id": purchase_id,
            "user_id": str(row["user_id"]),
            "product_id": str(row["product_id"]),
            "quantity": int(row["quantity"]),
            "price": float(row["price"]),
            "amount": float(amount),
            "category": str(row["category"]),
        })

    context = base_context()
    context["heap_result"] = top_purchases
    context["heap_size"] = len(df)
    context["heap_top_k"] = top_k
    context["message"] = "Самые дорогие покупки извлечены из Binary Max-Heap."
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/bootstrap", response_class=HTMLResponse)
def show_bootstrap(request: Request):
    result = analyze_user_spending(df, year=2025, repeats=1000, seed=42)
    context = base_context()
    context["bootstrap_result"] = result
    context["message"] = "Bootstrap оценил средние расходы пользователя за 2025 год."
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/similar-users", response_class=HTMLResponse)
def show_similar_users(
    request: Request,
    user_id: str,
    limit: int = 10,
    min_similarity: float = 0.0,
):
    if limit < 1 or limit > 50:
        raise HTTPException(status_code=400, detail="Количество результатов должно быть от 1 до 50")
    if not 0 <= min_similarity <= 1:
        raise HTTPException(status_code=400, detail="Сходство должно быть от 0 до 1")

    model = get_lsh_model()
    context = base_context()
    try:
        results, candidate_count = model.find_similar(
            user_id, limit=limit, min_similarity=min_similarity
        )
    except KeyError as error:
        context["message"] = str(error)
        return templates.TemplateResponse(
            request=request, name="index.html", context=context, status_code=404
        )

    context["similar_users_result"] = {
        "query_user": user_id,
        "query_products": len(model.profiles[user_id]),
        "candidate_count": candidate_count,
        "profile_count": len(model.profiles),
        "num_perm": model.num_perm,
        "band_count": model.band_count,
        "items": results,
    }
    context["message"] = "Похожие пользователи найдены через MinHash + LSH."
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/anomalies", response_class=HTMLResponse)
def show_anomalies(request: Request, top_k: int = 10):
    if top_k < 1 or top_k > 100:
        raise HTTPException(status_code=400, detail="top_k должен быть от 1 до 100")
    result = get_anomaly_results(top_k=top_k)
    context = base_context()
    context["anomaly_result"] = result
    context["message"] = "Isolation Forest нашёл покупки с наиболее необычными сочетаниями признаков."
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/stats", response_class=HTMLResponse)
def show_stats(request: Request):
    total = segment_tree.query(0, segment_tree.n - 1) if segment_tree.n else 0
    context = base_context()
    context["message"] = f"Общее количество товаров по Segment Tree: {total}"
    return templates.TemplateResponse(request=request, name="index.html", context=context)
