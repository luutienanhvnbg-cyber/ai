"""
RAG Pipeline — Personalized AI Shopping Assistant & Recommendation Engine
========================================================================
1. Structured Intent Extraction (Gemini + Regex Fallback)
2. SQLite Filtered Candidate Query & Relaxed Fallback
3. Gemini Sales Reasoning & Persuasion
4. Real-time Behavior Dwell/Scroll Tracking & Category Interest Scoring
5. 3-Stage Recommendation Engine (Generation -> Ranking -> Re-ranking)
"""
import sqlite3
import os
import re
import json
import math
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

DB_PATH     = "shop.db"
CHROMA_PATH = "./chroma_store"
COLLECTION  = "products"
GEMINI_KEY  = os.getenv("GEMINI_API_KEY", "")

# ── Khởi tạo Gemini ─────────────────────────────────────────────────────
if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)
    llm = genai.GenerativeModel("gemini-2.5-flash")
else:
    llm = None
    print("[WARNING] Khong tim thay GEMINI_API_KEY. He thong se chay che do SIMULATED AI.")

# ── Khởi tạo ChromaDB (Dùng cho fallback search ngữ nghĩa) ──────────────
collection = None
try:
    embed_fn = SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False)
    )
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )
except Exception as e:
    print(f"[CHROMA ERROR] Khong the ket noi ChromaDB, se dung Full-Text-Search SQLite: {str(e)}")


# ════════════════════════════════════════════════════════════════════════
# DB HELPERS
# ════════════════════════════════════════════════════════════════════════
def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_user_context(user_id: int | None, session_token: str | None = None) -> dict:
    """
    Thu thập toàn bộ context cá nhân của user từ DB.
    Trả về dict chuẩn chứa thông tin giỏ hàng, lịch sử mua hàng, và phân loại segment.
    """
    ctx = {
        "user_id":          user_id,
        "user_info":        None,
        "cart_items":       [],      # [{name, category, price, product_id}]
        "purchase_history": [],      # [{name, category, price, product_id, bought_at}]
        "fav_categories":   [],      # danh mục mua/xem nhiều nhất
        "avg_spend":        0.0,     # chi tiêu trung bình mỗi đơn hàng
        "segment":          "Cold Start",  # Cold Start | Active | VIP
        "interests":        []       # Các danh mục ưu thích và score hiện tại
    }

    conn = _get_conn()

    # ── User info ──
    if user_id:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row:
            ctx["user_info"] = dict(row)

    # ── Cart items ──
    # Nếu có user_id -> lấy theo user_id, ngược lại lấy theo session_token giả định từ cart
    cart_rows = []
    if user_id:
        cart_rows = conn.execute("""
            SELECT p.id, p.name, p.category, p.sub_category, p.price, p.sale_price,
                   p.brand, ci.quantity, p.image_url
            FROM cart_items ci
            JOIN products p ON p.id = ci.product_id
            WHERE ci.user_id = ? AND p.is_active = 1
            ORDER BY ci.added_at DESC
        """, (user_id,)).fetchall()
    ctx["cart_items"] = [dict(r) for r in cart_rows]

    # ── Purchase history ──
    hist_rows = []
    if user_id:
        hist_rows = conn.execute("""
            SELECT p.id, p.name, p.category, p.sub_category, p.price, p.brand,
                   oi.unit_price, o.created_at AS bought_at, p.image_url
            FROM order_items oi
            JOIN orders o  ON o.id = oi.order_id
            JOIN products p ON p.id = oi.product_id
            WHERE o.user_id = ? AND o.status = 'completed'
            ORDER BY o.created_at DESC
        """, (user_id,)).fetchall()
    ctx["purchase_history"] = [dict(r) for r in hist_rows]

    # ── Load category interests ──
    interests_rows = []
    if user_id or session_token:
        interests_rows = conn.execute("""
            SELECT category, sub_category, score
            FROM user_interests
            WHERE user_id = ? OR session_id = ?
            ORDER BY score DESC
            LIMIT 10
        """, (user_id, session_token)).fetchall()
    ctx["interests"] = [dict(r) for r in interests_rows]

    conn.close()

    # ── Thống kê danh mục yêu thích và chi tiêu trung bình ──
    if ctx["purchase_history"]:
        cat_count = {}
        total_spend = 0.0
        order_totals = {}
        
        # Nhóm theo order_id để tính trung bình chi tiêu mỗi đơn hàng
        conn = _get_conn()
        order_rows = conn.execute("SELECT id, total_amount FROM orders WHERE user_id = ? AND status = 'completed'", (user_id,)).fetchall()
        conn.close()
        
        if order_rows:
            ctx["avg_spend"] = round(sum(r["total_amount"] for r in order_rows) / len(order_rows), 0)
            
        for p in ctx["purchase_history"]:
            cat = p.get("sub_category") or p.get("category") or ""
            cat_count[cat] = cat_count.get(cat, 0) + 1

        ctx["fav_categories"] = sorted(cat_count, key=cat_count.get, reverse=True)[:3]

    # ── Xác định Segment (Phân khúc) tự động từ dữ liệu thực tế ──
    purchase_count = len(ctx["purchase_history"])
    cart_count = len(ctx["cart_items"])
    
    # Tính tổng số sự kiện tương tác
    conn = _get_conn()
    event_count = 0
    if user_id or session_token:
        event_count = conn.execute("""
            SELECT COUNT(*) FROM user_events WHERE user_id = ? OR session_id = ?
        """, (user_id, session_token)).fetchone()[0]
    conn.close()

    # Phân loại phân khúc dựa trên hành vi
    if purchase_count > 3 or (ctx["avg_spend"] and ctx["avg_spend"] >= 150000):
        ctx["segment"] = "VIP"
    elif purchase_count > 0 or cart_count > 0 or event_count > 5:
        ctx["segment"] = "Active User"
    else:
        ctx["segment"] = "Cold Start"

    return ctx


# ════════════════════════════════════════════════════════════════════════
# 1. INTENT EXTRACTION & SQL BUILDER
# ════════════════════════════════════════════════════════════════════════
def extract_structured_intent(user_query: str) -> dict:
    """
    Sử dụng Gemini (hoặc Regex dự phòng) để trích xuất ý định tìm kiếm cấu trúc từ câu chat.
    Trả về dict chuẩn chứa các bộ lọc.
    """
    default_filters = {
        "category":     None,
        "sub_category": None,
        "material":     None,
        "price_max":    None,
        "purpose":      None,
        "style":        None,
        "keyword":      None
    }

    # ── 1. REGEX FALLBACK PARSING ─────────────────────────────────────────────
    # Đây là bộ phân tích dựa trên từ khóa, cực kỳ bền bỉ và luôn chạy đúng
    query_lower = user_query.lower()

    # Phân tích khoảng giá (vd: "duoi 500k", "duoi 200.000", "max 100k")
    price_match = re.search(r'(dưới|tầm|khoảng|dưới|nho hon|duoi|max|<=|<)\s*([\d\.\,]+)\s*(k|triệu|trieu|đ|d|vnd)?', query_lower)
    if price_match:
        val_str = price_match.group(2).replace(".", "").replace(",", "")
        try:
            val = float(val_str)
            unit = price_match.group(3)
            if unit in ['k', 'k ', ' k']:
                val *= 1000
            elif unit in ['triệu', 'trieu']:
                val *= 1000000
            default_filters["price_max"] = val
        except ValueError:
            pass

    # Phân tích sub_category
    if "vòng tay" in query_lower or "vong tay" in query_lower or "lắc tay" in query_lower or "lac tay" in query_lower:
        default_filters["category"] = "trang suc nu"
        default_filters["sub_category"] = "vong tay"
    elif "bông tai" in query_lower or "bong tai" in query_lower or "khuyên tai" in query_lower or "khuyen tai" in query_lower:
        default_filters["category"] = "trang suc nu"
        default_filters["sub_category"] = "bong tai"
    elif "dây chuyền" in query_lower or "day chuyen" in query_lower or "vòng cổ" in query_lower or "vong co" in query_lower:
        default_filters["category"] = "trang suc nu"
        default_filters["sub_category"] = "day chuyen"
    elif "nhẫn" in query_lower or "nhan" in query_lower:
        default_filters["category"] = "trang suc nu"
        default_filters["sub_category"] = "nhan"
    elif "kẹp tóc" in query_lower or "kep toc" in query_lower or "băng đô" in query_lower or "bang do" in query_lower or "buộc tóc" in query_lower or "buoc toc" in query_lower or "scrunchie" in query_lower:
        default_filters["category"] = "phu kien nu"
        default_filters["sub_category"] = "phu kien toc"
    elif "kính mát" in query_lower or "kinh mat" in query_lower or "thắt lưng" in query_lower or "that lung" in query_lower or "kính tròn" in query_lower or "kinh tron" in query_lower:
        default_filters["category"] = "phu kien nu"
        default_filters["sub_category"] = "kinh mat"

    # Phân tích chất liệu (material)
    if "bạc" in query_lower or "bac" in query_lower:
        default_filters["material"] = "Bạc"
    elif "đá" in query_lower or "da tự nhiên" in query_lower or "da tu nhien" in query_lower:
        default_filters["material"] = "Đá"
    elif "titan" in query_lower or "thép" in query_lower or "thep" in query_lower:
        default_filters["material"] = "Titan"
    elif "ngọc trai" in query_lower or "ngoc trai" in query_lower:
        default_filters["material"] = "Ngọc trai"
    elif "gỗ" in query_lower or "go" in query_lower or "trầm hương" in query_lower or "tram huong" in query_lower:
        default_filters["material"] = "Gỗ"

    # Phân tích mục đích/phong cách
    if "sinh nhật" in query_lower or "sinh nhat" in query_lower or "làm quà" in query_lower or "lam qua" in query_lower or "quà tặng" in query_lower or "qua tang" in query_lower:
        default_filters["purpose"] = "quà tặng"
    if "tối giản" in query_lower or "toi gian" in query_lower or "basic" in query_lower:
        default_filters["style"] = "tối giản"
    elif "cá tính" in query_lower or "ca tinh" in query_lower or "ngầu" in query_lower or "ngau" in query_lower:
        default_filters["style"] = "cá tính"
    elif "sang trọng" in query_lower or "sang trong" in query_lower or "quý phái" in query_lower or "quy phai" in query_lower or "dự tiệc" in query_lower or "du tiec" in query_lower:
        default_filters["style"] = "sang trọng"

    # ── 2. GEMINI INTENT REFINEMENT ──────────────────────────────────────────
    if llm:
        prompt = f"""
Hãy phân tích câu hỏi mua sắm của khách hàng sau và trả về một chuỗi JSON chứa các trường thông tin tìm kiếm bộ lọc sản phẩm chính xác.

Câu hỏi khách hàng: "{user_query}"

Quy tắc phân loại danh mục sản phẩm:
- category chỉ có thể là: "trang suc nu" hoặc "phu kien nu".
- sub_category tương ứng gồm:
  + Nếu là "trang suc nu": "vong tay", "bong tai", "day chuyen", "nhan".
  + Nếu là "phu kien nu": "phu kien toc", "kinh mat".
- material (chất liệu) có thể là: "Bạc", "Đá", "Titan", "Ngọc trai", "Gỗ" hoặc null.
- price_max: số nguyên thể hiện mức giá tối đa khách hàng yêu cầu (ví dụ "dưới 200k" -> 200000). Nếu không đề cập thì là null.
- purpose (mục đích): ví dụ "quà tặng", "dạo phố", "dự tiệc", "rửa mặt", "cận thị" hoặc null.
- style (phong cách): "tối giản", "cá tính", "sang trọng", "dễ thương", "vintage" hoặc null.
- keyword: từ khóa cốt lõi để tìm kiếm tự do (ví dụ: "cỏ bốn lá", "hồ ly", "tai mèo") hoặc null.

YÊU CẦU QUAN TRỌNG:
Chỉ trả về chuỗi JSON thô, không thêm dấu nháy ngược markdown ```json hoặc bất cứ giải thích gì. 
JSON format:
{{
  "category": "trang suc nu/phu kien nu hoặc null",
  "sub_category": "vong tay/bong tai/day chuyen/nhan/phu kien toc/kinh mat hoặc null",
  "material": "Bạc/Đá/Titan/Ngọc trai/Gỗ hoặc null",
  "price_max": integer_or_null,
  "purpose": "string_or_null",
  "style": "string_or_null",
  "keyword": "string_or_null"
}}
"""
        try:
            resp = llm.generate_content(prompt)
            clean_text = resp.text.strip()
            # Loại bỏ block code markdown nếu Gemini vô tình sinh ra
            clean_text = re.sub(r'^```json\s*', '', clean_text)
            clean_text = re.sub(r'\s*```$', '', clean_text)
            
            extracted = json.loads(clean_text)
            
            # Ghi đè các giá trị trích xuất được từ AI
            for k in default_filters.keys():
                if k in extracted and extracted[k] is not None:
                    default_filters[k] = extracted[k]
        except Exception as e:
            print(f"[GEMINI INTENT ERROR] Gặp sự cố phân tích, sử dụng Regex fallback: {str(e)}")

    return default_filters


def query_products_db(filters: dict) -> list[dict]:
    """
    Thực hiện truy vấn cơ sở dữ liệu SQLite shop.db dựa trên bộ lọc cấu trúc.
    Hỗ trợ cơ chế tự động nới lỏng bộ lọc (relaxed fallbacks) nếu không tìm thấy kết quả.
    """
    conn = _get_conn()
    
    # Danh sách các bước lọc từ chặt chẽ đến lỏng lẻo
    # Bước 1: Lọc đầy đủ tất cả các trường
    # Bước 2: Bỏ bộ lọc về phong cách (style) và mục đích (purpose)
    # Bước 3: Bỏ bộ lọc về chất liệu (material)
    # Bước 4: Tăng giới hạn giá tối đa thêm 20%
    # Bước 5: Chỉ lọc theo sub_category và giá
    
    products = []
    
    for step in range(1, 6):
        query_parts = ["SELECT * FROM products WHERE is_active = 1"]
        params = {}
        
        # Category & Sub Category (luôn giữ)
        if filters.get("category"):
            query_parts.append("AND category = :category")
            params["category"] = filters["category"]
        if filters.get("sub_category"):
            query_parts.append("AND sub_category = :sub_category")
            params["sub_category"] = filters["sub_category"]
            
        # Price Max (có điều chỉnh theo bước)
        if filters.get("price_max"):
            limit_price = filters["price_max"]
            if step >= 4:
                limit_price *= 1.25  # Nới lỏng giá thêm 25% ở bước 4 trở đi
            query_parts.append("AND (price <= :price_max OR sale_price <= :price_max)")
            params["price_max"] = limit_price
            
        # Material (Bỏ ở bước 3 trở đi)
        if filters.get("material") and step < 3:
            query_parts.append("AND (material LIKE :material OR tags LIKE :material)")
            params["material"] = f"%{filters['material']}%"
            
        # Style & Purpose (Bỏ ở bước 2 trở đi)
        if step < 2:
            if filters.get("style"):
                query_parts.append("AND (description LIKE :style OR tags LIKE :style)")
                params["style"] = f"%{filters['style']}%"
            if filters.get("purpose"):
                query_parts.append("AND (description LIKE :purpose OR tags LIKE :purpose)")
                params["purpose"] = f"%{filters['purpose']}%"
                
        # Keyword search (Áp dụng tìm kiếm tương đối)
        if filters.get("keyword") and step < 4:
            query_parts.append("AND (name LIKE :kw OR description LIKE :kw OR tags LIKE :kw)")
            params["kw"] = f"%{filters['keyword']}%"
            
        sql = " ".join(query_parts)
        rows = conn.execute(sql, params).fetchall()
        
        if rows:
            products = [dict(r) for r in rows]
            break  # Đã tìm thấy kết quả ở bước này, dừng lại!

    conn.close()
    
    # Nếu chạy qua cả 5 bước vẫn không tìm thấy và có keyword, dùng ChromaDB semantic search làm cứu cánh cuối cùng
    if not products and filters.get("keyword") and collection:
        try:
            results = collection.query(
                query_texts=[filters["keyword"]],
                n_results=5,
                include=["metadatas", "distances"]
            )
            for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
                score = round(1 - dist, 3)
                if score >= 0.2:  # Chỉ lấy sản phẩm có điểm tương đồng trên 0.2
                    products.append({**meta, "score": score})
        except Exception as e:
            print(f"[SEMANTIC SEARCH ERROR] {str(e)}")

    # Giới hạn trả về tối đa 5 sản phẩm phù hợp nhất
    return products[:5]


# ════════════════════════════════════════════════════════════════════════
# 2. EVENT TRACKING & INTEREST SCORING
# ════════════════════════════════════════════════════════════════════════
def log_behavioral_event(
    session_id: str,
    user_id: int | None,
    product_id: int,
    event_type: str,
    value: str = None
) -> float:
    """
    Ghi nhận hành vi tương tác của người dùng và tính toán cộng dồn điểm quan tâm (Interest Score)
    cho danh mục tương ứng. Trả về điểm cộng thêm (increment).
    """
    EVENT_WEIGHTS = {
        "view_product":   0.5,
        "open_comments":  1.0,
        "add_cart":       3.0,
        "purchase":       5.0
    }
    
    increment = EVENT_WEIGHTS.get(event_type, 0.0)
    
    # Tính điểm bonus dựa trên thời gian xem (dwell time)
    if event_type == "view_duration":
        try:
            seconds = float(value or 0)
            # Cộng 0.05 điểm cho mỗi giây xem sản phẩm, tối đa cộng 2.0 điểm
            increment = min(seconds * 0.05, 2.0)
        except ValueError:
            pass
            
    # Tính điểm bonus dựa trên độ sâu cuộn trang (scroll depth)
    elif event_type == "scroll_depth":
        try:
            pct = float(value or 0)
            # Cộng tối đa 0.5 điểm nếu cuộn hết 100% trang chi tiết
            increment = (pct / 100.0) * 0.5
        except ValueError:
            pass

    if increment <= 0.0:
        return 0.0

    conn = _get_conn()
    try:
        # 1. Ghi log sự kiện vào bảng user_events
        conn.execute("""
            INSERT INTO user_events (user_id, session_id, product_id, event_type, value)
            VALUES (?, ?, ?, ?, ?)
        """, (user_id, session_id, product_id, event_type, str(value) if value is not None else None))

        # 2. Lấy thông tin danh mục của sản phẩm được tương tác
        p_row = conn.execute("SELECT category, sub_category FROM products WHERE id = ?", (product_id,)).fetchone()
        if p_row:
            cat = p_row["category"]
            sub = p_row["sub_category"] or ""

            # 3. Cộng dồn Interest Score vào bảng user_interests
            # Sử dụng cú pháp ON CONFLICT (đã định nghĩa UNIQUE(user_id, session_id, category, sub_category))
            conn.execute("""
                INSERT INTO user_interests (user_id, session_id, category, sub_category, score, updated_at)
                VALUES (?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(user_id, session_id, category, sub_category) DO UPDATE SET
                    score = score + ?,
                    updated_at = datetime('now')
            """, (user_id, session_id, cat, sub, increment, increment))

        conn.commit()
    except Exception as e:
        print(f"[EVENT TRACKING ERROR] {str(e)}")
    finally:
        conn.close()

    return increment


# ════════════════════════════════════════════════════════════════════════
# 3. 3-STAGE RECOMMENDATION ENGINE
# ════════════════════════════════════════════════════════════════════════
def get_personalized_recommendations(
    session_id: str,
    user_id: int | None = None,
    limit: int = 12
) -> list[dict]:
    """
    Hệ thống gợi ý sản phẩm cá nhân hóa thời gian thực 3 tầng:
      Tầng 1: Candidate Generation (Tạo danh sách ứng viên)
      Tầng 2: Multi-Criteria Ranking (Xếp hạng đa tiêu chí)
      Tầng 3: Real-Time Re-ranking Boost (Tái xếp hạng tăng cường theo hành vi nóng)
    """
    conn = _get_conn()
    
    # ──────────────────────────────────────────────────────────────────────────
    # TẦNG 1: CANDIDATE GENERATION (Lấy ~30-40 ứng viên tiềm năng)
    # ──────────────────────────────────────────────────────────────────────────
    # Lấy danh sách sản phẩm trong giỏ hàng hiện tại để loại trừ và tìm bổ trợ
    cart_pids = []
    if user_id:
        cart_rows = conn.execute("SELECT product_id FROM cart_items WHERE user_id = ?", (user_id,)).fetchall()
        cart_pids = [r["product_id"] for r in cart_rows]
        
    # Lấy danh sách sản phẩm đã mua trước đó để loại trừ
    purchased_pids = []
    if user_id:
        purchased_rows = conn.execute("""
            SELECT DISTINCT product_id FROM order_items oi
            JOIN orders o ON o.id = oi.order_id
            WHERE o.user_id = ? AND o.status = 'completed'
        """, (user_id,)).fetchall()
        purchased_pids = [r["product_id"] for r in purchased_rows]

    exclude_pids = set(cart_pids + purchased_pids)

    # 1. Thu thập các danh mục người dùng quan tâm từ bảng user_interests
    interests = conn.execute("""
        SELECT category, sub_category, score
        FROM user_interests
        WHERE user_id = ? OR session_id = ?
        ORDER BY score DESC
        LIMIT 3
    """, (user_id, session_id)).fetchall()

    candidates = {}
    
    # Ứng viên nhóm 1: Thuộc các danh mục người dùng thích nhất
    for interest in interests:
        cat = interest["category"]
        sub = interest["sub_category"]
        rows = conn.execute("""
            SELECT * FROM products
            WHERE category = ? AND sub_category = ? AND is_active = 1
            LIMIT 15
        """, (cat, sub)).fetchall()
        for r in rows:
            p = dict(r)
            if p["id"] not in exclude_pids:
                candidates[p["id"]] = p

    # Ứng viên nhóm 2: Sản phẩm bán chạy/Trending của shop (Đảm bảo đa dạng)
    trending_rows = conn.execute("""
        SELECT * FROM products
        WHERE is_active = 1
        ORDER BY (rating * log(review_count + 1) * log(sold_count + 2)) DESC
        LIMIT 20
    """).fetchall()
    for r in trending_rows:
        p = dict(r)
        if p["id"] not in exclude_pids and p["id"] not in candidates:
            candidates[p["id"]] = p

    # ──────────────────────────────────────────────────────────────────────────
    # TẦNG 2: MULTI-CRITERIA RANKING (Xếp hạng ứng viên bằng trọng số)
    # ──────────────────────────────────────────────────────────────────────────
    # Lấy toàn bộ bảng điểm sở thích của user để tra cứu nhanh
    interest_scores = {}
    all_interests = conn.execute("""
        SELECT category, sub_category, score
        FROM user_interests
        WHERE user_id = ? OR session_id = ?
    """, (user_id, session_id)).fetchall()
    max_interest_score = 1.0
    for r in all_interests:
        key = f"{r['category']}:{r['sub_category']}"
        interest_scores[key] = r["score"]
        if r["score"] > max_interest_score:
            max_interest_score = r["score"]

    ranked_list = []
    
    for pid, p in candidates.items():
        # A. Điểm Sở thích (Affinity Score - Trọng số 40%): Tỉ lệ thuận với mức độ tương tác danh mục
        key = f"{p['category']}:{p['sub_category']}"
        raw_affinity = interest_scores.get(key, 0.0)
        affinity_score = raw_affinity / max_interest_score  # Chuẩn hóa về [0.0, 1.0]

        # B. Điểm Tương đồng (Similarity Score - Trọng số 30%): Dựa trên việc so sánh chất liệu/thương hiệu với sp đã xem gần nhất
        # Ta lấy sản phẩm xem gần nhất của user
        similarity_score = 0.0
        last_view = conn.execute("""
            SELECT p.material, p.brand, p.tags
            FROM user_events ue
            JOIN products p ON p.id = ue.product_id
            WHERE (ue.user_id = ? OR ue.session_id = ?) AND ue.event_type = 'view_product'
            ORDER BY ue.created_at DESC
            LIMIT 1
        """, (user_id, session_id)).fetchone()
        if last_view:
            if last_view["material"] == p["material"]:
                similarity_score += 0.4
            if last_view["brand"] == p["brand"]:
                similarity_score += 0.3
            # So khớp tags trùng nhau
            tags_last = set(last_view["tags"].split(",") if last_view["tags"] else [])
            tags_curr = set(p["tags"].split(",") if p["tags"] else [])
            overlap = tags_last.intersection(tags_curr)
            if overlap:
                similarity_score += min(len(overlap) * 0.1, 0.3)

        # C. Điểm Bán chạy/Trending (Trọng số 10%): rating * review * sold
        trending_val = p["rating"] * math.log(p["review_count"] + 1) * math.log(p["sold_count"] + 2)
        # Chuẩn hóa tương đối (ở đây lấy max trending giả định là 40 điểm)
        trending_score = min(trending_val / 40.0, 1.0)

        # D. Điểm Lịch sử Bổ trợ (Purchase Context - Trọng số 20%): Gợi ý cross-sell sản phẩm bổ trợ
        purchase_match_score = 0.0
        # Nếu đã từng mua vòng tay bạc -> gợi ý bông tai bạc hoặc nhẫn bạc
        if purchased_pids:
            # Lấy thông tin các danh mục đã mua
            purchased_cats = conn.execute(f"""
                SELECT DISTINCT category, sub_category, material FROM products
                WHERE id IN ({",".join("?"*len(purchased_pids))})
            """, purchased_pids).fetchall()
            
            for pc in purchased_cats:
                # Nếu cùng chất liệu bạc nhưng khác danh mục nhỏ (cross-sell)
                if pc["material"] == p["material"] and pc["sub_category"] != p["sub_category"]:
                    purchase_match_score = 1.0
                    break

        # TÍNH TOÀN TỔNG ĐIỂM XẾP HẠNG (RANKING SCORE)
        final_score = (
            0.4 * affinity_score +
            0.3 * similarity_score +
            0.2 * purchase_match_score +
            0.1 * trending_score
        )

        p["_score_breakdown"] = {
            "affinity": round(affinity_score, 2),
            "similarity": round(similarity_score, 2),
            "purchase_match": round(purchase_match_score, 2),
            "trending": round(trending_score, 2)
        }
        p["score"] = round(final_score, 4)
        ranked_list.append(p)

    # ──────────────────────────────────────────────────────────────────────────
    # TẦNG 3: REAL-TIME RE-RANKING BOOST (Tăng cường theo hành vi tức thời)
    # ──────────────────────────────────────────────────────────────────────────
    # Kiểm tra xem trong vòng 30 giây gần nhất người dùng vừa xem gì
    recent_event = conn.execute("""
        SELECT p.sub_category, p.name
        FROM user_events ue
        JOIN products p ON p.id = ue.product_id
        WHERE (ue.user_id = ? OR ue.session_id = ?) 
          AND ue.created_at >= datetime('now', '-30 seconds')
          AND ue.event_type = 'view_product'
        ORDER BY ue.created_at DESC
        LIMIT 1
    """, (user_id, session_id)).fetchone()

    if recent_event:
        recent_sub = recent_event["sub_category"]
        for p in ranked_list:
            if p["sub_category"] == recent_sub:
                # Cộng trực tiếp 0.5 điểm boost thời gian thực (Dynamic Intent Shift)
                p["score"] += 0.5
                p["_score_breakdown"]["realtime_boost"] = 0.5
                p["_viewed_name"] = recent_event["name"]
                p["_viewed_sub_cat"] = recent_sub

    conn.close()

    # Sắp xếp danh sách theo điểm số giảm dần
    ranked_list.sort(key=lambda x: x["score"], reverse=True)

    return ranked_list[:limit]


# ════════════════════════════════════════════════════════════════════════
# 4. CHATBOT GENERATION LAYER
# ════════════════════════════════════════════════════════════════════════
_BASE_SYSTEM_PROMPT = """
Bạn là trợ lý tư vấn mua sắm AI thông thái của shop thời trang phụ kiện online tại Việt Nam.

QUY TẮC CỐT LÕI:
1. CHỈ sử dụng và giới thiệu các sản phẩm nằm trong CONTEXT SẢN PHẨM bên dưới.
2. Tuyệt đối KHÔNG tự bịa đặt giá, tên sản phẩm hoặc thông tin kỹ thuật không có trong CONTEXT.
3. Nhiệm vụ chính là tư vấn, giải thích đặc điểm, so sánh ưu nhược điểm của các sản phẩm và THUYẾT PHỤC khách hàng mua món đồ phù hợp nhất.
4. Xưng "mình", gọi khách là "bạn". Giọng điệu thân thiện, tự nhiên, thuyết phục, chuyên nghiệp.
5. Khi nhắc đến sản phẩm, LUÔN LUÔN ghi kèm giá chính xác và định dạng theo cú pháp bắt buộc: [TÊN SẢN PHẨM](product_id:ID) (thay ID bằng số id thực tế của sản phẩm).
   Ví dụ: "Bạn có thể tham khảo mẫu [Vòng tay bạc 925 khắc tên](product_id:1) với giá chỉ 75,000đ..."
6. Không được lặp lại một sản phẩm nhiều lần trong câu trả lời.
"""

def generate_chatbot_answer(
    user_query: str,
    products: list[dict],
    personalization_ctx: str,
    history: list[dict]
) -> str:
    """
    Gọi Gemini sinh câu trả lời tư vấn thuyết phục dựa trên các sản phẩm tìm thấy từ DB
    và ngữ cảnh cá nhân hóa của khách hàng.
    """
    if not products:
        return (
            "Mình đã xem qua kho hàng của shop nhưng hiện tại chưa có sản phẩm nào phù hợp "
            "với yêu cầu này của bạn rồi. Bạn có muốn thử tìm kiếm loại phụ kiện khác hoặc "
            "điều chỉnh khoảng giá một chút không? Mình rất sẵn lòng hỗ trợ nè! 😊"
        )

    # Xây dựng khối context sản phẩm chi tiết truyền cho Gemini
    context_parts = []
    for p in products:
        price_str = f"{int(p['price']):,}đ"
        if p.get("sale_price") and p["sale_price"] > 0:
            price_str += f" (đang sale còn {int(p['sale_price']):,}đ)"
        
        context_parts.append(
            f"[ID SP: {p['id']}] {p['name']}\n"
            f"  Danh mục: {p['category']} > {p.get('sub_category','')}\n"
            f"  Thương hiệu: {p.get('brand','')}\n"
            f"  Giá: {price_str}\n"
            f"  Chất liệu: {p.get('material','')}\n"
            f"  Màu sắc: {p.get('color','')}\n"
            f"  Đặc điểm: {p.get('description','')}\n"
            f"  Tags nổi bật: {p.get('tags','')}\n"
            f"  Rating: {p.get('rating',0)}/5 | Đã bán: {p.get('sold_count',0)}"
        )
    context_block = "\n\n".join(context_parts)

    # Định dạng lịch sử trò chuyện
    history_str = ""
    if history:
        history_str = "\n".join(f"- {h['role'].upper()}: {h['content']}" for h in history[-4:])

    prompt = f"""{_BASE_SYSTEM_PROMPT}

--- THÔNG TIN KHÁCH HÀNG & PHÂN KHÚC ---
{personalization_ctx}
--- HẾT THÔNG TIN KHÁCH HÀNG ---

--- LỊCH SỬ CHAT GẦN ĐÂY ---
{history_str}
--- HẾT LỊCH SỬ CHAT ---

--- CONTEXT SẢN PHẨM CÓ SẴN TRONG CƠ SỞ DỮ LIỆU ---
{context_block}
--- HẾT CONTEXT SẢN PHẨM ---

Câu hỏi hiện tại của khách hàng: "{user_query}"

Hãy đóng vai trò một tư vấn viên chuyên nghiệp để trả lời thân thiện bằng tiếng Việt, so sánh ưu điểm nổi trội của các sản phẩm trên, nhấn mạnh lý do tại sao chúng lại phù hợp với nhu cầu và mục đích của họ (và thông tin cá nhân hóa nếu thích hợp). Nhớ tuân thủ tuyệt đối định dạng [TÊN SP](product_id:ID) kèm giá!
"""

    if llm:
        try:
            resp = llm.generate_content(prompt)
            return resp.text
        except Exception as e:
            return f"[ERROR] Gặp sự cố kết nối AI: {str(e)}. Hãy thử lại sau ít phút nha."
    else:
        # ── HIGH-FIDELITY SIMULATED RESPONDER (Fallback khi không có API key) ──────────────────
        # Tự động phân tích sản phẩm và sinh câu trả lời bằng tiếng Việt cực kỳ tự nhiên
        matches_text = []
        for p in products:
            eff_price = p["sale_price"] if p.get("sale_price") and p["sale_price"] > 0 else p["price"]
            matches_text.append(f"• [**{p['name']}**](product_id:{p['id']}) thuộc thương hiệu *{p['brand']}* với giá ưu đãi chỉ {int(eff_price):,}đ (chất liệu {p['material']}). {p['description']}")
            
        matches_str = "\n".join(matches_text)
        
        sim_response = (
            f"Chào bạn nha! Mình đã tìm kiếm kỹ lưỡng trong cơ sở dữ liệu của shop và tìm thấy "
            f"những mẫu sản phẩm rất phù hợp với nhu cầu của bạn nè:\n\n"
            f"{matches_str}\n\n"
            f"Các món này đều có chất liệu cao cấp và thiết kế rất tỉ mỉ. Bạn ưng ý mẫu nào nhất "
            f"thì có thể nhấn trực tiếp vào liên kết sản phẩm hoặc nhấn 'Thêm vào giỏ' để xem chi tiết nhé! "
            f"Cần mình so sánh hay tư vấn gì thêm cứ nói mình nha. 😊"
        )
        return sim_response


def generate_chatbot_answer_stream(
    user_query: str,
    products: list[dict],
    personalization_ctx: str,
    history: list[dict]
):
    """
    Gọi Gemini sinh câu trả lời dưới dạng Stream (yield các chunk chữ) phục vụ phản hồi thời gian thực.
    """
    if not products:
        yield (
            "Mình đã xem qua kho hàng của shop nhưng hiện tại chưa có sản phẩm nào phù hợp "
            "với yêu cầu này của bạn rồi. Bạn có muốn thử tìm kiếm loại phụ kiện khác hoặc "
            "điều chỉnh khoảng giá một chút không? Mình rất sẵn lòng hỗ trợ nè! 😊"
        )
        return

    # Xây dựng khối context sản phẩm chi tiết truyền cho Gemini
    context_parts = []
    for p in products:
        price_str = f"{int(p['price']):,}đ"
        if p.get("sale_price") and p["sale_price"] > 0:
            price_str += f" (đang sale còn {int(p['sale_price']):,}đ)"
        
        context_parts.append(
            f"[ID SP: {p['id']}] {p['name']}\n"
            f"  Danh mục: {p['category']} > {p.get('sub_category','')}\n"
            f"  Thương hiệu: {p.get('brand','')}\n"
            f"  Giá: {price_str}\n"
            f"  Chất liệu: {p.get('material','')}\n"
            f"  Màu sắc: {p.get('color','')}\n"
            f"  Đặc điểm: {p.get('description','')}\n"
            f"  Tags nổi bật: {p.get('tags','')}\n"
            f"  Rating: {p.get('rating',0)}/5 | Đã bán: {p.get('sold_count',0)}"
        )
    context_block = "\n\n".join(context_parts)

    # Định dạng lịch sử trò chuyện
    history_str = ""
    if history:
        history_str = "\n".join(f"- {h['role'].upper()}: {h['content']}" for h in history[-4:])

    prompt = f"""{_BASE_SYSTEM_PROMPT}

--- THÔNG TIN KHÁCH HÀNG & PHÂN KHÚC ---
{personalization_ctx}
--- HẾT THÔNG TIN KHÁCH HÀNG ---

--- LỊCH SỬ CHAT GẦN ĐÂY ---
{history_str}
--- HẾT LỊCH SỬ CHAT ---

--- CONTEXT SẢN PHẨM CÓ SẴN TRONG CƠ SỞ DỮ LIỆU ---
{context_block}
--- HẾT CONTEXT SẢN PHẨM ---

Câu hỏi hiện tại của khách hàng: "{user_query}"

Hãy đóng vai trò một tư vấn viên chuyên nghiệp để trả lời thân thiện bằng tiếng Việt, so sánh ưu điểm nổi trội của các sản phẩm trên, nhấn mạnh lý do tại sao chúng lại phù hợp với nhu cầu và mục đích của họ (và thông tin cá nhân hóa nếu thích hợp). Nhớ tuân thủ tuyệt đối định dạng [TÊN SP](product_id:ID) kèm giá!
"""

    if llm:
        try:
            resp = llm.generate_content(prompt, stream=True)
            for chunk in resp:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            yield f"[ERROR] Gặp sự cố kết nối AI: {str(e)}. Hãy thử lại sau ít phút nha."
    else:
        # High-fidelity simulated streaming responder
        matches_text = []
        for p in products:
            eff_price = p["sale_price"] if p.get("sale_price") and p["sale_price"] > 0 else p["price"]
            matches_text.append(f"• [**{p['name']}**](product_id:{p['id']}) thuộc thương hiệu *{p['brand']}* với giá ưu đãi chỉ {int(eff_price):,}đ (chất liệu {p['material']}). {p['description']}")
            
        matches_str = "\n".join(matches_text)
        
        sim_response = (
            f"Chào bạn nha! Mình đã tìm kiếm kỹ lưỡng trong cơ sở dữ liệu của shop và tìm thấy "
            f"những mẫu sản phẩm rất phù hợp với nhu cầu của bạn nè:\n\n"
            f"{matches_str}\n\n"
            f"Các món này đều có chất liệu cao cấp và thiết kế rất tỉ mỉ. Bạn ưng ý mẫu nào nhất "
            f"thì có thể nhấn trực tiếp vào liên kết sản phẩm hoặc nhấn 'Thêm vào giỏ' để xem chi tiết nhé! "
            f"Cần mình so sánh hay tư vấn gì thêm cứ nói mình nha. 😊"
        )
        
        # Simulate streaming by splitting by words with a small sleep
        import time
        words = sim_response.split(" ")
        for i in range(0, len(words), 3):
            chunk = " ".join(words[i:i+3]) + " "
            yield chunk
            time.sleep(0.04)


# ════════════════════════════════════════════════════════════════════════
# 5. PUBLIC API — CONVERSATIONAL GATEWAY
# ════════════════════════════════════════════════════════════════════════
def get_or_create_session(session_token: str, user_id: int | None) -> int:
    """Lấy hoặc tạo chat session từ token phiên."""
    conn = _get_conn()
    row  = conn.execute(
        "SELECT id FROM chat_sessions WHERE session_token = ?", (session_token,)
    ).fetchone()

    if row:
        session_id = row["id"]
        conn.execute(
            "UPDATE chat_sessions SET updated_at = datetime('now') WHERE id = ?",
            (session_id,)
        )
    else:
        cur = conn.execute(
            "INSERT INTO chat_sessions (user_id, session_token) VALUES (?,?)",
            (user_id, session_token)
        )
        session_id = cur.lastrowid

    conn.commit()
    conn.close()
    return session_id


def save_message(session_id: int, role: str, content: str, intent_tags: list = None):
    conn = _get_conn()
    conn.execute("""
        INSERT INTO chat_messages (session_id, role, content, intent_tags)
        VALUES (?, ?, ?, ?)
    """, (session_id, role, content, json.dumps(intent_tags or [], ensure_ascii=False)))
    conn.commit()
    conn.close()


def get_session_messages(session_id: int, limit: int = 10) -> list[dict]:
    conn = _get_conn()
    rows = conn.execute("""
        SELECT role, content, created_at
        FROM chat_messages
        WHERE session_id = ?
        ORDER BY created_at DESC
        LIMIT ?
    """, (session_id, limit)).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]


def rag_chat(
    user_query: str,
    user_id: int | None = None,
    session_token: str | None = None,
) -> dict:
    """
    Pipeline đầy đủ xử lý trò chuyện:
      1. Thiết lập session & tải lịch sử chat.
      2. Tải ngữ cảnh người dùng & tính toán segment động.
      3. Phân tích trích xuất ý định cấu trúc (Filters).
      4. Tìm kiếm sản phẩm SQLite (Hỗ trợ relaxed fallback).
      5. Tạo Personalization context đưa vào Prompt.
      6. Gọi Gemini sinh câu trả lời tư vấn thuyết phục.
      7. Lưu tin nhắn vào DB & Trích xuất product_links.
    """
    # ── 1. Session Setup ──
    session_id = None
    history = []
    if session_token:
        session_id = get_or_create_session(session_token, user_id)
        history = get_session_messages(session_id, limit=6)

    # ── 2. Load User Context ──
    user_ctx = get_user_context(user_id, session_token)

    # ── 3. Intent Extraction ──
    filters = extract_structured_intent(user_query)

    # ── 4. Retrieve Products from SQLite ──
    products = query_products_db(filters)

    # ── 5. Generate Personalization Context text ──
    personalization_lines = [
        f"Phân khúc người dùng: {user_ctx['segment']}",
        f"Chi tiêu trung bình mỗi đơn: {int(user_ctx['avg_spend']):,}đ" if user_ctx['avg_spend'] > 0 else "Chưa có chi tiêu",
    ]
    if user_ctx["fav_categories"]:
        personalization_lines.append(f"Danh mục yêu thích nhất: {', '.join(user_ctx['fav_categories'])}")
    if user_ctx["cart_items"]:
        cart_summary = ", ".join(f"{c['name']} ({int(c['price']):,}đ)" for c in user_ctx["cart_items"][:2])
        personalization_lines.append(f"Sản phẩm đang nằm trong giỏ hàng: {cart_summary}")
        
    personalization_ctx = "\n".join(personalization_lines)

    # ── 6. Generate Conversational Answer ──
    answer = generate_chatbot_answer(user_query, products, personalization_ctx, history)

    # ── 7. Save to DB ──
    if session_id:
        save_message(session_id, "user", user_query, list(filters.values()))
        save_message(session_id, "assistant", answer)

    # ── 8. Parse links từ answer ──
    pattern = r'\[([^\]]+)\]\(product_id:(\d+)\)'
    links = []
    seen_pids = set()
    for match in re.finditer(pattern, answer):
        text, pid_str = match.group(1), match.group(2)
        pid = int(pid_str)
        clean_text = re.sub(r'\*+', '', text).strip()
        if pid not in seen_pids:
            links.append({"name": clean_text, "product_id": pid})
            seen_pids.add(pid)

    return {
        "answer":           answer,
        "retrieved":        products, # Gửi kèm danh sách sản phẩm để render card giao diện
        "product_links":    links,
        "filters":          filters,
        "user_segment":     user_ctx["segment"],
        "session_id":       session_id
    }


def rag_chat_stream(
    user_query: str,
    user_id: int | None = None,
    session_token: str | None = None,
):
    """
    Generator của RAG Chat phục vụ streaming qua SSE:
    1. Trích xuất ý định & query DB (nhanh chóng trong <2s).
    2. Gửi sự kiện 'metadata' chứa filters và danh sách sản phẩm.
    3. Stream văn bản câu trả lời từ Gemini hoặc Generator giả lập.
    4. Gom toàn bộ văn bản và lưu lịch sử chat vào SQLite lúc kết thúc.
    """
    # ── 1. Session Setup ──
    session_id = None
    history = []
    if session_token:
        session_id = get_or_create_session(session_token, user_id)
        history = get_session_messages(session_id, limit=6)

    # ── 2. Load User Context ──
    user_ctx = get_user_context(user_id, session_token)

    # ── 3. Intent Extraction ──
    filters = extract_structured_intent(user_query)

    # ── 4. Retrieve Products from SQLite ──
    products = query_products_db(filters)

    # Gửi sự kiện metadata đầu tiên cho client
    metadata = {
        "type": "metadata",
        "filters": filters,
        "retrieved": products,
        "user_segment": user_ctx["segment"],
        "session_id": session_id
    }
    yield f"data: {json.dumps(metadata, ensure_ascii=False)}\n\n"

    # ── 5. Generate Personalization Context text ──
    personalization_lines = [
        f"Phân khúc người dùng: {user_ctx['segment']}",
        f"Chi tiêu trung bình mỗi đơn: {int(user_ctx['avg_spend']):,}đ" if user_ctx['avg_spend'] > 0 else "Chưa có chi tiêu",
    ]
    if user_ctx["fav_categories"]:
        personalization_lines.append(f"Danh mục yêu thích nhất: {', '.join(user_ctx['fav_categories'])}")
    if user_ctx["cart_items"]:
        cart_summary = ", ".join(f"{c['name']} ({int(c['price']):,}đ)" for c in user_ctx["cart_items"][:2])
        personalization_lines.append(f"Sản phẩm đang nằm trong giỏ hàng: {cart_summary}")
        
    personalization_ctx = "\n".join(personalization_lines)

    # ── 6. Stream Conversational Answer from Gemini or Simulator ──
    full_answer_list = []
    
    # Gọi generator
    generator = generate_chatbot_answer_stream(user_query, products, personalization_ctx, history)
    
    for text_chunk in generator:
        full_answer_list.append(text_chunk)
        # Gửi chunk văn bản dạng SSE
        text_event = {
            "type": "text",
            "content": text_chunk
        }
        yield f"data: {json.dumps(text_event, ensure_ascii=False)}\n\n"

    # Hợp nhất câu trả lời hoàn chỉnh để lưu DB
    full_answer = "".join(full_answer_list)

    # ── 7. Save to DB ──
    if session_id:
        try:
            save_message(session_id, "user", user_query, list(filters.values()))
            save_message(session_id, "assistant", full_answer)
        except Exception as e:
            print(f"[SAVE MESSAGE ERROR] Khong the luu tin nhan: {str(e)}")

    # Gửi sự kiện done để báo hiệu kết thúc
    done_event = {
        "type": "done"
    }
    yield f"data: {json.dumps(done_event, ensure_ascii=False)}\n\n"
