"""
RAG Pipeline — Personalized AI Shopping Assistant & Recommendation Engine
========================================================================
DA SUA: Ket noi MySQL (stdshop) thay vi SQLite.
        Dung google.generativeai (API cu) voi gemini-2.5-flash.
1. Structured Intent Extraction (Gemini + Regex Fallback)
2. MySQL Filtered Candidate Query & Relaxed Fallback
3. Gemini Sales Reasoning & Persuasion (SSE Streaming)
4. Real-time Behavior Dwell/Scroll Tracking & Category Interest Scoring
5. 3-Stage Recommendation Engine (Generation -> Ranking -> Re-ranking)
"""
import os
import re
import json
import math
import time
from datetime import datetime, date
from decimal import Decimal
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import google.generativeai as genai
from dotenv import load_dotenv
import mysql.connector
from mysql.connector import Error as MySQLError

load_dotenv()

CHROMA_PATH = "./chroma_store"
COLLECTION  = "products"
GEMINI_KEY  = os.getenv("GEMINI_API_KEY", "")

# ── Cau hinh MySQL (doc tu .env, dung chung voi Node.js) ────────────────
MYSQL_CFG = {
    "host":        os.getenv("DB_HOST",     "localhost"),
    "user":        os.getenv("DB_USER",     "root"),
    "password":    os.getenv("DB_PASSWORD", "123456"),
    "database":    os.getenv("DB_NAME",     "stdshop"),
    "charset":     "utf8mb4",
    "use_unicode": True,
    "autocommit":  False,
}

# ── Khoi tao Gemini (google.generativeai — API cu) ───────────────────────
if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)
    llm = genai.GenerativeModel("gemini-2.5-flash")
    print("[GEMINI] Da ket noi Gemini 2.5 Flash thanh cong.")
else:
    llm = None
    print("[WARNING] Khong tim thay GEMINI_API_KEY. Chay che do SIMULATED AI.")

# ── Khoi tao ChromaDB ────────────────────────────────────────────────────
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
    print(f"[CHROMA ERROR] {str(e)}")


# ════════════════════════════════════════════════════════════════════════
# DB HELPERS — MySQL
# ════════════════════════════════════════════════════════════════════════
def _get_conn():
    """Mo ket noi MySQL moi. Goi conn.close() sau khi dung xong."""
    return mysql.connector.connect(**MYSQL_CFG)


def _sanitize(obj):
    """Chuyen datetime/Decimal sang kieu co the JSON serialize."""
    if isinstance(obj, list):
        return [_sanitize(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return float(obj)
    return obj


def _fetchall(conn, sql: str, params: tuple = ()) -> list:
    """Chay SELECT, tra ve list[dict]. Tu dong chuyen ? -> %s."""
    sql_my = sql.replace("?", "%s")
    cur = conn.cursor(dictionary=True)
    cur.execute(sql_my, params)
    rows = cur.fetchall()
    cur.close()
    return rows or []


def _fetchone(conn, sql: str, params: tuple = ()):
    """Chay SELECT, tra ve dict dau tien hoac None."""
    rows = _fetchall(conn, sql, params)
    return rows[0] if rows else None


def _execute(conn, sql: str, params: tuple = ()) -> int:
    """Chay INSERT/UPDATE/DELETE. Tra ve lastrowid."""
    sql_my = sql.replace("?", "%s")
    cur = conn.cursor()
    cur.execute(sql_my, params)
    conn.commit()
    last_id = cur.lastrowid
    cur.close()
    return last_id


def _scalar(conn, sql: str, params: tuple = ()):
    """Tra ve gia tri vo huong dau tien cua query (dung cho COUNT)."""
    sql_my = sql.replace("?", "%s")
    cur = conn.cursor()
    cur.execute(sql_my, params)
    row = cur.fetchone()
    cur.close()
    return row[0] if row else 0


# ════════════════════════════════════════════════════════════════════════
# USER CONTEXT
# ════════════════════════════════════════════════════════════════════════
def get_user_context(user_id, session_token=None) -> dict:
    """
    Thu thap toan bo context ca nhan cua user tu MySQL.
    Tra ve dict chuan chua gio hang, lich su mua hang, va phan loai segment.
    """
    ctx = {
        "user_id":          user_id,
        "user_info":        None,
        "cart_items":       [],
        "purchase_history": [],
        "fav_categories":   [],
        "avg_spend":        0.0,
        "segment":          "Cold Start",
        "interests":        []
    }

    conn = _get_conn()
    try:
        # User info
        if user_id:
            row = _fetchone(conn,
                "SELECT id, name, phone, email FROM users WHERE id = ?",
                (user_id,))
            if row:
                ctx["user_info"] = row

        # Cart items — thu bang cart truoc, fallback sang cart_items
        if user_id:
            try:
                cart_rows = _fetchall(conn, """
                    SELECT p.id, p.name, p.category, p.price,
                           p.old_price AS sale_price, c.qty AS quantity,
                           p.img AS image_url
                    FROM cart c
                    JOIN products p ON p.id = c.product_id
                    WHERE c.user_id = ?
                    ORDER BY c.id DESC
                """, (user_id,))
            except Exception:
                try:
                    cart_rows = _fetchall(conn, """
                        SELECT p.id, p.name, p.category, p.price,
                               p.old_price AS sale_price, ci.quantity,
                               p.img AS image_url
                        FROM cart_items ci
                        JOIN products p ON p.id = ci.product_id
                        WHERE ci.user_id = ?
                        ORDER BY ci.id DESC
                    """, (user_id,))
                except Exception:
                    cart_rows = []
            ctx["cart_items"] = cart_rows

        # Purchase history
        if user_id:
            try:
                hist_rows = _fetchall(conn, """
                    SELECT p.id, p.name, p.category, p.price,
                           oi.price AS unit_price,
                           o.created_at AS bought_at,
                           p.img AS image_url
                    FROM order_items oi
                    JOIN orders o ON o.id = oi.order_id
                    JOIN products p ON p.id = oi.product_id
                    WHERE o.user_id = ?
                      AND o.status IN ('completed', 'done', 'delivered')
                    ORDER BY o.created_at DESC
                    LIMIT 20
                """, (user_id,))
            except Exception:
                hist_rows = []
            ctx["purchase_history"] = hist_rows

        # Category interests
        if user_id or session_token:
            try:
                ctx["interests"] = _fetchall(conn, """
                    SELECT category, sub_category, score
                    FROM user_interests
                    WHERE user_id = ? OR session_id = ?
                    ORDER BY score DESC
                    LIMIT 10
                """, (user_id, session_token))
            except Exception:
                ctx["interests"] = []

        # avg_spend
        if ctx["purchase_history"] and user_id:
            try:
                order_rows = _fetchall(conn, """
                    SELECT total_price AS total_amount
                    FROM orders
                    WHERE user_id = ?
                      AND status IN ('completed', 'done', 'delivered')
                """, (user_id,))
                if order_rows:
                    totals = [float(r.get("total_amount") or 0) for r in order_rows]
                    ctx["avg_spend"] = round(sum(totals) / len(totals), 0)
            except Exception:
                pass

            cat_count = {}
            for p in ctx["purchase_history"]:
                cat = p.get("category") or ""
                cat_count[cat] = cat_count.get(cat, 0) + 1
            ctx["fav_categories"] = sorted(cat_count, key=cat_count.get, reverse=True)[:3]

        # Segment classification
        purchase_count = len(ctx["purchase_history"])
        cart_count     = len(ctx["cart_items"])
        event_count    = 0
        if user_id or session_token:
            try:
                event_count = _scalar(conn,
                    "SELECT COUNT(*) FROM user_events WHERE user_id = ? OR session_id = ?",
                    (user_id, session_token))
            except Exception:
                pass

        if purchase_count > 3 or (ctx["avg_spend"] and ctx["avg_spend"] >= 150000):
            ctx["segment"] = "VIP"
        elif purchase_count > 0 or cart_count > 0 or event_count > 5:
            ctx["segment"] = "Active User"
        else:
            ctx["segment"] = "Cold Start"

    except MySQLError as e:
        print(f"[USER CONTEXT ERROR] {e}")
    finally:
        conn.close()

    return ctx


# ════════════════════════════════════════════════════════════════════════
# 1. INTENT EXTRACTION
# ════════════════════════════════════════════════════════════════════════
def extract_structured_intent(user_query: str) -> dict:
    """
    Trich xuat y dinh tim kiem cau truc tu cau chat.
    Dung Gemini chinh xac hon, co Regex fallback.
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

    query_lower = user_query.lower()

    # Phan tich gia
    price_match = re.search(
        r'(dưới|tầm|khoảng|duoi|max|<=|<)\s*([\d\.\,]+)\s*(k|triệu|trieu|đ|d)?',
        query_lower
    )
    if price_match:
        val_str = price_match.group(2).replace(".", "").replace(",", "")
        try:
            val  = float(val_str)
            unit = price_match.group(3) or ""
            if unit == "k":
                val *= 1000
            elif unit in ("triệu", "trieu"):
                val *= 1000000
            default_filters["price_max"] = val
        except ValueError:
            pass

    # Phan tich sub_category
    if any(k in query_lower for k in ["vòng tay", "vong tay", "lắc tay", "lac tay"]):
        default_filters["category"]     = "trang suc nu"
        default_filters["sub_category"] = "vong tay"
    elif any(k in query_lower for k in ["bông tai", "bong tai", "khuyên tai", "khuyen tai"]):
        default_filters["category"]     = "trang suc nu"
        default_filters["sub_category"] = "bong tai"
    elif any(k in query_lower for k in ["dây chuyền", "day chuyen", "vòng cổ", "vong co"]):
        default_filters["category"]     = "trang suc nu"
        default_filters["sub_category"] = "day chuyen"
    elif any(k in query_lower for k in ["nhẫn", "nhan"]):
        default_filters["category"]     = "trang suc nu"
        default_filters["sub_category"] = "nhan"
    elif any(k in query_lower for k in ["kẹp tóc", "kep toc", "băng đô", "bang do",
                                         "buộc tóc", "buoc toc", "scrunchie"]):
        default_filters["category"]     = "phu kien nu"
        default_filters["sub_category"] = "phu kien toc"
    elif any(k in query_lower for k in ["kính mát", "kinh mat", "thắt lưng", "that lung"]):
        default_filters["category"]     = "phu kien nu"
        default_filters["sub_category"] = "kinh mat"

    # Phan tich chat lieu
    if any(k in query_lower for k in ["bạc", "bac"]):
        default_filters["material"] = "Bạc"
    elif any(k in query_lower for k in ["titan", "thép", "thep"]):
        default_filters["material"] = "Titan"
    elif any(k in query_lower for k in ["ngọc trai", "ngoc trai"]):
        default_filters["material"] = "Ngọc trai"
    elif any(k in query_lower for k in ["gỗ", "tram huong", "trầm hương"]):
        default_filters["material"] = "Gỗ"
    elif any(k in query_lower for k in ["đá", "da tu nhien"]):
        default_filters["material"] = "Đá"

    # Phan tich muc dich / phong cach
    if any(k in query_lower for k in ["sinh nhật", "sinh nhat", "làm quà", "qua tang", "quà tặng"]):
        default_filters["purpose"] = "quà tặng"
    if any(k in query_lower for k in ["tối giản", "toi gian", "basic"]):
        default_filters["style"] = "tối giản"
    elif any(k in query_lower for k in ["cá tính", "ca tinh", "ngầu"]):
        default_filters["style"] = "cá tính"
    elif any(k in query_lower for k in ["sang trọng", "sang trong", "dự tiệc", "du tiec"]):
        default_filters["style"] = "sang trọng"

    # Gemini refinement
    if llm:
        prompt = f"""Phan tich cau hoi mua sam sau va tra ve JSON chua bo loc tim kiem.

Cau hoi: "{user_query}"

Quy tac:
- category: "trang suc nu" hoac "phu kien nu" hoac null
- sub_category: "vong tay"/"bong tai"/"day chuyen"/"nhan"/"phu kien toc"/"kinh mat" hoac null
- material: "Bac"/"Da"/"Titan"/"Ngoc trai"/"Go" hoac null
- price_max: so nguyen (vi du "duoi 200k" -> 200000) hoac null
- purpose: "qua tang"/"dao pho"/"du tiec" hoac null
- style: "toi gian"/"ca tinh"/"sang trong"/"de thuong"/"vintage" hoac null
- keyword: tu khoa chinh de tim kiem hoac null

Chi tra ve JSON thuan tuy, khong markdown, khong giai thich:
{{"category":null,"sub_category":null,"material":null,"price_max":null,"purpose":null,"style":null,"keyword":null}}"""

        try:
            resp       = llm.generate_content(prompt)
            clean_text = resp.text.strip()
            clean_text = re.sub(r"^```json\s*", "", clean_text)
            clean_text = re.sub(r"\s*```$",     "", clean_text)
            extracted  = json.loads(clean_text)
            for k in default_filters:
                if k in extracted and extracted[k] is not None:
                    default_filters[k] = extracted[k]
        except Exception as e:
            print(f"[GEMINI INTENT ERROR] {e}")

    return default_filters


# ════════════════════════════════════════════════════════════════════════
# 2. PRODUCT QUERY — MySQL voi Relaxed Fallback
# ════════════════════════════════════════════════════════════════════════
def query_products_db(filters: dict) -> list:
    """
    Truy van MySQL stdshop dua tren bo loc cau truc.
    5 buoc noi long dan de dam bao luon co ket qua.
    Gop ca 2 nguon: `products` (shop) va `listings` (thanh ly, chi status='approved'
    vi day la luc TU VAN/GOI Y MUA cho khach — khong duoc goi y listing
    dang pending/rejected/sold cho nguoi mua khac).
    """
    conn     = _get_conn()
    products = []

    try:
        for step in range(1, 6):
            parts  = [
                "SELECT *, img AS image_url, old_price AS sale_price,"
                " sold AS sold_count FROM products WHERE 1=1"
            ]
            params = []

            if filters.get("category"):
                parts.append("AND category = %s")
                params.append(filters["category"])

            if filters.get("sub_category"):
                parts.append("AND sub_category = %s")
                params.append(filters["sub_category"])

            if filters.get("price_max"):
                limit_price = filters["price_max"] * (1.25 if step >= 4 else 1.0)
                parts.append("AND (price <= %s OR (old_price IS NOT NULL AND old_price <= %s))")
                params += [limit_price, limit_price]

            if filters.get("material") and step < 3:
                parts.append("AND (description LIKE %s OR name LIKE %s)")
                params += [f"%{filters['material']}%", f"%{filters['material']}%"]

            if step < 2:
                if filters.get("style"):
                    parts.append("AND description LIKE %s")
                    params.append(f"%{filters['style']}%")
                if filters.get("purpose"):
                    parts.append("AND description LIKE %s")
                    params.append(f"%{filters['purpose']}%")

            if filters.get("keyword") and step < 4:
                parts.append("AND (name LIKE %s OR description LIKE %s)")
                params += [f"%{filters['keyword']}%", f"%{filters['keyword']}%"]

            parts.append("LIMIT 10")
            rows = _fetchall(conn, " ".join(parts), tuple(params))

            if rows:
                products = rows
                break

    except MySQLError as e:
        print(f"[QUERY PRODUCTS ERROR] {e}")
    finally:
        conn.close()

    for p in products:
        p["source"] = "product"

    # Gop them listings thanh ly (chi 'approved') cung bo loc tuong tu
    listings = _query_listings_db(filters)
    for l in listings:
        l["source"] = "listing"
    products = products + listings

    # Fallback ChromaDB (semantic search tren ca products + listings da index)
    if not products and filters.get("keyword") and collection:
        try:
            results = collection.query(
                query_texts=[filters["keyword"]],
                n_results=8,
                include=["metadatas", "distances"]
            )
            for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
                score = round(1 - dist, 3)
                # Chi goi y listing dang approved khi tu van mua hang
                if meta.get("source") == "listing" and meta.get("status") != "approved":
                    continue
                if score >= 0.2:
                    products.append({**meta, "score": score})
        except Exception as e:
            print(f"[SEMANTIC SEARCH ERROR] {e}")

    return products[:5]


def _query_listings_db(filters: dict) -> list:
    """
    Truy van bang `listings` (thanh ly ngang hang), CHI lay status='approved'
    vi day phuc vu tu van/goi y mua cho khach. Chuan hoa ten cot giong
    `products` (image_url, sale_price, sold_count, brand, sub_category=NULL)
    de gop chung danh sach de dang.
    """
    conn     = _get_conn()
    listings = []

    try:
        for step in range(1, 6):
            parts = [
                """SELECT l.*, u.name AS brand,
                          (SELECT li.url FROM listing_images li
                           WHERE li.listing_id = l.id
                           ORDER BY li.sort_order LIMIT 1) AS image_url,
                          l.old_price AS sale_price,
                          0 AS sold_count, NULL AS sub_category
                   FROM listings l
                   LEFT JOIN users u ON u.id = l.user_id
                   WHERE l.status = 'approved'"""
            ]
            params = []

            if filters.get("category"):
                parts.append("AND l.category = %s")
                params.append(filters["category"])

            if filters.get("price_max"):
                limit_price = filters["price_max"] * (1.25 if step >= 4 else 1.0)
                parts.append("AND (l.price <= %s OR (l.old_price IS NOT NULL AND l.old_price <= %s))")
                params += [limit_price, limit_price]

            if filters.get("material") and step < 3:
                parts.append("AND (l.description LIKE %s OR l.title LIKE %s)")
                params += [f"%{filters['material']}%", f"%{filters['material']}%"]

            if step < 2:
                if filters.get("style"):
                    parts.append("AND l.description LIKE %s")
                    params.append(f"%{filters['style']}%")
                if filters.get("purpose"):
                    parts.append("AND l.description LIKE %s")
                    params.append(f"%{filters['purpose']}%")

            if filters.get("keyword") and step < 4:
                parts.append("AND (l.title LIKE %s OR l.description LIKE %s)")
                params += [f"%{filters['keyword']}%", f"%{filters['keyword']}%"]

            parts.append("LIMIT 10")
            rows = _fetchall(conn, " ".join(parts), tuple(params))

            if rows:
                listings = rows
                break

    except MySQLError as e:
        print(f"[QUERY LISTINGS ERROR] {e}")
    finally:
        conn.close()

    # `listings` dung cot `title` thay vi `name` cua products -> chuan hoa
    for l in listings:
        if "name" not in l or not l.get("name"):
            l["name"] = l.get("title")

    return listings


# ════════════════════════════════════════════════════════════════════════
# 3. EVENT TRACKING & INTEREST SCORING
# ════════════════════════════════════════════════════════════════════════
def log_behavioral_event(session_id, user_id, product_id, event_type, value=None) -> float:
    """Ghi nhan hanh vi tuong tac va tinh diem quan tam (Interest Score)."""
    EVENT_WEIGHTS = {
        "view_product":  0.5,
        "open_comments": 1.0,
        "add_cart":      3.0,
        "purchase":      5.0
    }

    increment = EVENT_WEIGHTS.get(event_type, 0.0)

    if event_type == "view_duration":
        try:
            increment = min(float(value or 0) * 0.05, 2.0)
        except ValueError:
            pass
    elif event_type == "scroll_depth":
        try:
            increment = (float(value or 0) / 100.0) * 0.5
        except ValueError:
            pass

    if increment <= 0.0:
        return 0.0

    conn = _get_conn()
    try:
        _execute(conn,
            "INSERT INTO user_events (user_id, session_id, product_id, event_type, value)"
            " VALUES (?, ?, ?, ?, ?)",
            (user_id, session_id, product_id, event_type,
             str(value) if value is not None else None))

        p_row = _fetchone(conn, "SELECT category FROM products WHERE id = ?", (product_id,))
        if p_row:
            cat = p_row.get("category", "")
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO user_interests
                    (user_id, session_id, category, sub_category, score, updated_at)
                VALUES (%s, %s, %s, %s, %s, NOW())
                ON DUPLICATE KEY UPDATE
                    score = score + VALUES(score),
                    updated_at = NOW()
            """, (user_id, session_id, cat, "", increment))
            conn.commit()
            cur.close()

    except MySQLError as e:
        print(f"[EVENT TRACKING ERROR] {e}")
        try:
            conn.rollback()
        except Exception:
            pass
    finally:
        conn.close()

    return increment


# ════════════════════════════════════════════════════════════════════════
# 4. 3-STAGE RECOMMENDATION ENGINE
# ════════════════════════════════════════════════════════════════════════
def get_personalized_recommendations(session_id, user_id=None, limit=12) -> list:
    """
    He thong goi y san pham ca nhan hoa 3 tang:
    Tang 1: Candidate Generation
    Tang 2: Multi-Criteria Ranking
    Tang 3: Real-Time Re-ranking Boost
    """
    conn = _get_conn()

    try:
        # Tang 1: Candidates
        cart_pids      = []
        purchased_pids = []

        if user_id:
            try:
                rows = _fetchall(conn,
                    "SELECT product_id FROM cart WHERE user_id = ?", (user_id,))
                cart_pids = [r["product_id"] for r in rows]
            except Exception:
                try:
                    rows = _fetchall(conn,
                        "SELECT product_id FROM cart_items WHERE user_id = ?", (user_id,))
                    cart_pids = [r["product_id"] for r in rows]
                except Exception:
                    pass

            try:
                rows = _fetchall(conn, """
                    SELECT DISTINCT oi.product_id
                    FROM order_items oi
                    JOIN orders o ON o.id = oi.order_id
                    WHERE o.user_id = ?
                      AND o.status IN ('completed', 'done', 'delivered')
                """, (user_id,))
                purchased_pids = [r["product_id"] for r in rows]
            except Exception:
                pass

        exclude_pids = set(cart_pids + purchased_pids)

        interests = []
        try:
            interests = _fetchall(conn, """
                SELECT category, sub_category, score
                FROM user_interests
                WHERE user_id = ? OR session_id = ?
                ORDER BY score DESC LIMIT 3
            """, (user_id, session_id))
        except Exception:
            pass

        candidates = {}

        for interest in interests:
            cat = interest.get("category", "")
            try:
                rows = _fetchall(conn, """
                    SELECT *, img AS image_url, old_price AS sale_price,
                           sold AS sold_count, IFNULL(rating, 4.0) AS rating
                    FROM products WHERE category = ? LIMIT 15
                """, (cat,))
                for r in rows:
                    if r["id"] not in exclude_pids:
                        candidates[r["id"]] = r
            except Exception:
                pass

        try:
            rows = _fetchall(conn, """
                SELECT *, img AS image_url, old_price AS sale_price,
                       sold AS sold_count, IFNULL(rating, 4.0) AS rating
                FROM products
                ORDER BY (IFNULL(rating, 4.0) * LOG(sold + 2)) DESC
                LIMIT 20
            """)
            for r in rows:
                if r["id"] not in exclude_pids and r["id"] not in candidates:
                    candidates[r["id"]] = r
        except Exception:
            pass

        # Tang 2: Ranking
        interest_scores    = {}
        max_interest_score = 1.0

        try:
            all_interests = _fetchall(conn, """
                SELECT category, sub_category, score
                FROM user_interests
                WHERE user_id = ? OR session_id = ?
            """, (user_id, session_id))
            for r in all_interests:
                key = f"{r.get('category','')}:{r.get('sub_category','')}"
                sc  = float(r.get("score") or 0)
                interest_scores[key] = sc
                if sc > max_interest_score:
                    max_interest_score = sc
        except Exception:
            pass

        ranked_list = []

        for pid, p in candidates.items():
            key       = f"{p.get('category','')}:{p.get('sub_category','')}"
            aff_score = interest_scores.get(key, 0.0) / max_interest_score

            sim_score = 0.0
            try:
                last_view = _fetchone(conn, """
                    SELECT p.category FROM user_events ue
                    JOIN products p ON p.id = ue.product_id
                    WHERE (ue.user_id = ? OR ue.session_id = ?)
                      AND ue.event_type = 'view_product'
                    ORDER BY ue.created_at DESC LIMIT 1
                """, (user_id, session_id))
                if last_view and last_view.get("category") == p.get("category"):
                    sim_score = 0.5
            except Exception:
                pass

            rating      = float(p.get("rating") or 4.0)
            sold        = int(p.get("sold_count") or p.get("sold") or 0)
            trend_score = min(rating * math.log(sold + 2) / 40.0, 1.0)

            cross_score = 0.0
            if purchased_pids:
                try:
                    ph = ",".join(["%s"] * len(purchased_pids))
                    pc_rows = _fetchall(conn,
                        f"SELECT DISTINCT category FROM products WHERE id IN ({ph})",
                        tuple(purchased_pids))
                    for pc in pc_rows:
                        if pc.get("category") == p.get("category"):
                            cross_score = 0.5
                            break
                except Exception:
                    pass

            p["score"] = round(
                0.4 * aff_score + 0.3 * sim_score +
                0.2 * cross_score + 0.1 * trend_score, 4)
            p["_score_breakdown"] = {
                "affinity":       round(aff_score,   2),
                "similarity":     round(sim_score,   2),
                "purchase_match": round(cross_score, 2),
                "trending":       round(trend_score, 2),
                "realtime_boost": False
            }
            ranked_list.append(p)

        # Tang 3: Realtime boost
        try:
            recent = _fetchone(conn, """
                SELECT p.category FROM user_events ue
                JOIN products p ON p.id = ue.product_id
                WHERE (ue.user_id = ? OR ue.session_id = ?)
                  AND ue.created_at >= DATE_SUB(NOW(), INTERVAL 30 SECOND)
                  AND ue.event_type = 'view_product'
                ORDER BY ue.created_at DESC LIMIT 1
            """, (user_id, session_id))
            if recent:
                for p in ranked_list:
                    if p.get("category") == recent.get("category"):
                        p["score"] += 0.5
                        p["_score_breakdown"]["realtime_boost"] = True
        except Exception:
            pass

    except MySQLError as e:
        print(f"[RECOMMENDATIONS ERROR] {e}")
        return []
    finally:
        conn.close()

    ranked_list.sort(key=lambda x: x["score"], reverse=True)
    return ranked_list[:limit]


# ════════════════════════════════════════════════════════════════════════
# 5. CHATBOT ANSWER GENERATION
# ════════════════════════════════════════════════════════════════════════
_BASE_SYSTEM_PROMPT = """
Ban la tro ly tu van mua sam AI than thien cua AURA — vua co san pham SHOP
(hang chinh hang) vua co san pham THANH LY (do nguoi dung khac dang ban lai).

QUY TAC BAT BUOC (TUAN THU 100%):
1. Chi gioi thieu toi da 3 san pham phu hop nhat trong danh sach CONTEXT duoi day.
2. Tra loi cuc ky ngan gon (TONG CONG DUOI 180 TU).
3. Trinh bay theo danh sach gach dau dong '- ' ro rang.
4. Moi san pham chi mo ta 1-2 cau ngan: ten, gia va 1 diem noi bat nhat.
5. Khi nhac den san pham, LUON dung dinh dang: [TEN SAN PHAM](product_id:ID_CO_PREFIX)
   trong do ID_CO_PREFIX LAY NGUYEN TU [ID:...] trong CONTEXT (vi du p_3 hoac l_7).
   Vi du: "- [Nhan bac basic](product_id:p_1) - Gia: 50,000d. Bac 925 sang bong."
6. Voi san pham nguon THANH LY: PHAI nhac ro day la hang nguoi ban lai (khong phai
   hang shop moi 100%), neu co thi neu tinh trang va khu vuc de khach can nhac.
7. Khong viet lan man, khong lap lai thong tin.
8. Xung "minh", goi khach la "ban". Giong dieu than thien, tu nhien.
9. Ket thuc bang 1 cau hoi ngan (duoi 10 tu) goi mo nhu cau.
"""


def _build_product_context_short(products: list) -> str:
    """Xay dung context san pham ngan gon cho Gemini."""
    parts = []
    for p in products[:3]:
        price_str  = f"{int(float(p['price'])):,}d"
        sale_price = p.get("sale_price") or p.get("old_price")
        if sale_price and float(sale_price) > 0:
            price_str = f"{int(float(sale_price)):,}d (sale tu {int(float(p['price'])):,}d)"
        short_desc = re.split(r"[.?!]", p.get("description", "") or "")[0].strip()
        is_listing = p.get("source") == "listing"
        tag = "[THANH LY]" if is_listing else "[SHOP]"
        pid_prefixed = f"l_{p['id']}" if is_listing else f"p_{p['id']}"
        extra = ""
        if is_listing:
            cond = p.get("condition_label") or p.get("condition_val") or ""
            loc  = p.get("location") or ""
            extra = f" | Tinh trang: {cond} | KV: {loc}" if (cond or loc) else ""
        parts.append(
            f"- {tag} [ID:{pid_prefixed}] {p['name']} | Gia: {price_str}{extra} | {short_desc}."
        )
    return "\n".join(parts)


def _build_product_context_full(products: list) -> str:
    """Xay dung context san pham day du cho Gemini stream."""
    parts = []
    for p in products[:3]:
        price_str  = f"{int(float(p['price'])):,}d"
        sale_price = p.get("sale_price") or p.get("old_price")
        if sale_price and float(sale_price) > 0:
            price_str += f" (sale con {int(float(sale_price)):,}d)"
        is_listing = p.get("source") == "listing"
        pid_prefixed = f"l_{p['id']}" if is_listing else f"p_{p['id']}"
        tag = "THANH LY (do nguoi dung khac dang ban lai)" if is_listing else "SHOP (hang chinh hang)"
        extra_lines = ""
        if is_listing:
            cond = p.get("condition_label") or p.get("condition_val") or "khong ro"
            loc  = p.get("location") or "khong ro"
            extra_lines = f"\n  Tinh trang: {cond}\n  Khu vuc: {loc}\n  Nguoi ban: {p.get('brand') or ''}"
        parts.append(
            f"[ID:{pid_prefixed}] {p['name']} — Nguon: {tag}\n"
            f"  Danh muc: {p.get('category','')}\n"
            f"  Gia: {price_str}\n"
            f"  Dac diem: {(p.get('description') or '')[:120]}\n"
            f"  Rating: {p.get('rating',0)}/5 | Da ban: {p.get('sold_count') or p.get('sold',0)}"
            f"{extra_lines}"
        )
    return "\n\n".join(parts)


def generate_chatbot_answer(user_query, products, personalization_ctx, history) -> str:
    """Goi Gemini sinh cau tra loi tu van (khong stream)."""
    if not products:
        return (
            "Minh da xem qua kho hang cua shop nhung hien tai chua co san pham nao phu hop. "
            "Ban co muon thu tim kiem loai phu kien khac hoac dieu chinh khoang gia khong? 😊"
        )

    context_block = _build_product_context_short(products)
    history_str   = "\n".join(
        f"- {h['role'].upper()}: {h['content']}" for h in history[-4:]
    ) if history else ""

    prompt = f"""{_BASE_SYSTEM_PROMPT}

--- THONG TIN KHACH HANG ---
{personalization_ctx}
---

--- LICH SU CHAT ---
{history_str}
---

--- CONTEXT SAN PHAM ---
{context_block}
---

Cau hoi: "{user_query}"
"""

    if llm:
        try:
            resp = llm.generate_content(prompt)
            return resp.text
        except Exception as e:
            return f"[ERROR] Gap su co ket noi AI: {str(e)}. Hay thu lai sau it phut nha."
    else:
        matches = []
        for p in products[:3]:
            ep = float(p.get("sale_price") or p.get("old_price") or p["price"])
            pid_prefixed = f"l_{p['id']}" if p.get("source") == "listing" else f"p_{p['id']}"
            matches.append(
                f"- [**{p['name']}**](product_id:{pid_prefixed}) "
                f"gia chi {int(ep):,}d. {(p.get('description') or '')[:60]}."
            )
        return (
            "Minh tim thay nhung mau san pham phu hop:\n\n"
            + "\n".join(matches)
            + "\n\nBan thich kieu nao nhat?"
        )


def generate_chatbot_answer_stream(user_query, products, personalization_ctx, history):
    """Goi Gemini sinh cau tra loi dang Stream (yield cac chunk chu) phuc vu SSE."""
    if not products:
        yield (
            "Minh da xem qua kho hang nhung hien chua co san pham phu hop. "
            "Ban thu tim kiem loai khac hoac dieu chinh gia nhe? 😊"
        )
        return

    context_block = _build_product_context_full(products)
    history_str   = "\n".join(
        f"- {h['role'].upper()}: {h['content']}" for h in history[-4:]
    ) if history else ""

    prompt = f"""{_BASE_SYSTEM_PROMPT}

--- THONG TIN KHACH HANG ---
{personalization_ctx}
---

--- LICH SU CHAT ---
{history_str}
---

--- CONTEXT SAN PHAM ---
{context_block}
---

Cau hoi: "{user_query}"

Hay tu van ngan gon, than thien. Nho dung dinh dang [TEN SP](product_id:ID) kem gia!
"""

    if llm:
        try:
            resp = llm.generate_content(prompt, stream=True)
            for chunk in resp:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            yield f"[ERROR] Gap su co AI: {str(e)}. Thu lai sau nhe."
    else:
        matches = []
        for p in products[:3]:
            ep = float(p.get("sale_price") or p.get("old_price") or p["price"])
            pid_prefixed = f"l_{p['id']}" if p.get("source") == "listing" else f"p_{p['id']}"
            matches.append(
                f"- [**{p['name']}**](product_id:{pid_prefixed}) "
                f"gia {int(ep):,}d. {(p.get('description') or '')[:60]}."
            )
        sim = (
            "Minh tim thay nhung san pham rat phu hop:\n\n"
            + "\n".join(matches)
            + "\n\nBan ung y mau nao? 😊"
        )
        words = sim.split(" ")
        for i in range(0, len(words), 3):
            yield " ".join(words[i:i+3]) + " "
            time.sleep(0.04)


# ════════════════════════════════════════════════════════════════════════
# 6. SESSION & MESSAGE MANAGEMENT
# ════════════════════════════════════════════════════════════════════════
def get_or_create_session(session_token: str, user_id) -> int:
    """Lay hoac tao chat session tu token phien trong MySQL."""
    conn = _get_conn()
    try:
        row = _fetchone(conn,
            "SELECT id FROM chat_sessions WHERE session_token = ?", (session_token,))
        if row:
            session_id = row["id"]
            cur = conn.cursor()
            cur.execute(
                "UPDATE chat_sessions SET updated_at = NOW() WHERE id = %s", (session_id,))
            conn.commit()
            cur.close()
        else:
            session_id = _execute(conn,
                "INSERT INTO chat_sessions (user_id, session_token, updated_at)"
                " VALUES (?, ?, NOW())",
                (user_id, session_token))
        return session_id
    except MySQLError as e:
        print(f"[SESSION ERROR] {e}")
        return 0
    finally:
        conn.close()


def save_message(session_id: int, role: str, content: str, intent_tags=None):
    """Luu tin nhan chat vao MySQL."""
    if not session_id:
        return
    conn = _get_conn()
    try:
        _execute(conn,
            "INSERT INTO chat_messages (session_id, role, content, intent_tags)"
            " VALUES (?, ?, ?, ?)",
            (session_id, role, content,
             json.dumps(intent_tags or [], ensure_ascii=False)))
    except MySQLError as e:
        print(f"[SAVE MESSAGE ERROR] {e}")
    finally:
        conn.close()


def get_session_messages(session_id: int, limit: int = 10) -> list:
    """Lay lich su chat cua session tu MySQL."""
    if not session_id:
        return []
    conn = _get_conn()
    try:
        rows = _fetchall(conn, """
            SELECT role, content, created_at
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        """, (session_id, limit))
        return list(reversed(rows))
    except MySQLError as e:
        print(f"[GET MESSAGES ERROR] {e}")
        return []
    finally:
        conn.close()


# ════════════════════════════════════════════════════════════════════════
# 7. PUBLIC API — CONVERSATIONAL GATEWAY
# ════════════════════════════════════════════════════════════════════════
def _build_personalization_ctx(user_ctx: dict) -> str:
    lines = [
        f"Phan khuc nguoi dung: {user_ctx['segment']}",
        f"Chi tieu trung binh: {int(user_ctx['avg_spend']):,}d"
        if user_ctx["avg_spend"] > 0 else "Chua co chi tieu",
    ]
    if user_ctx["fav_categories"]:
        lines.append(f"Danh muc yeu thich: {', '.join(user_ctx['fav_categories'])}")
    if user_ctx["cart_items"]:
        cs = ", ".join(
            f"{c['name']} ({int(float(c['price'])):,}d)"
            for c in user_ctx["cart_items"][:2]
        )
        lines.append(f"Gio hang: {cs}")
    return "\n".join(lines)


def rag_chat(user_query: str, user_id=None, session_token=None) -> dict:
    """Pipeline day du xu ly tro chuyen (khong stream)."""
    session_id = None
    history    = []
    if session_token:
        session_id = get_or_create_session(session_token, user_id)
        history    = get_session_messages(session_id, limit=6)

    user_ctx           = get_user_context(user_id, session_token)
    filters            = extract_structured_intent(user_query)
    products           = query_products_db(filters)
    personalization_ctx = _build_personalization_ctx(user_ctx)
    answer             = generate_chatbot_answer(user_query, products, personalization_ctx, history)

    if session_id:
        save_message(session_id, "user",      user_query, list(filters.values()))
        save_message(session_id, "assistant", answer)

    links     = []
    seen_keys = set()
    for match in re.finditer(r'\[([^\]]+)\]\(product_id:(?:(p|l)_)?(\d+)\)', answer):
        src_letter = match.group(2)
        raw_id     = int(match.group(3))
        source     = "listing" if src_letter == "l" else "product"
        key        = (source, raw_id)
        if key not in seen_keys:
            links.append({"name": re.sub(r'\*+', '', match.group(1)).strip(),
                          "product_id": raw_id,
                          "source": source})
            seen_keys.add(key)

    return {
        "answer":        answer,
        "retrieved":     _sanitize(products),
        "product_links": links,
        "filters":       filters,
        "user_segment":  user_ctx["segment"],
        "session_id":    session_id
    }


def rag_chat_stream(user_query: str, user_id=None, session_token=None):
    """
    Generator cua RAG Chat phuc vu SSE Streaming.
    Yield cac event: metadata -> text chunks -> done.
    """
    session_id = None
    history    = []
    if session_token:
        session_id = get_or_create_session(session_token, user_id)
        history    = get_session_messages(session_id, limit=6)

    user_ctx = get_user_context(user_id, session_token)
    filters  = extract_structured_intent(user_query)
    products = query_products_db(filters)

    # Event 1: metadata
    yield f"data: {json.dumps({'type':'metadata','filters':filters,'retrieved':_sanitize(products),'user_segment':user_ctx['segment'],'session_id':session_id}, ensure_ascii=False)}\n\n"

    personalization_ctx = _build_personalization_ctx(user_ctx)

    # Event 2: text chunks
    full_answer_list = []
    for chunk in generate_chatbot_answer_stream(user_query, products, personalization_ctx, history):
        full_answer_list.append(chunk)
        yield f"data: {json.dumps({'type':'text','content':chunk}, ensure_ascii=False)}\n\n"

    full_answer = "".join(full_answer_list)

    # Luu vao MySQL
    if session_id:
        try:
            save_message(session_id, "user",      user_query, list(filters.values()))
            save_message(session_id, "assistant", full_answer)
        except Exception as e:
            print(f"[SAVE MESSAGE ERROR] {e}")

    # Event 3: done
    yield f"data: {json.dumps({'type':'done'}, ensure_ascii=False)}\n\n"