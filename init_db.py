"""
init_db.py — Khởi tạo ChromaDB index từ MySQL (stdshop)
=========================================================
⚠️  Script này KHÔNG tạo SQLite nữa.
    Data sản phẩm sống trong MySQL (do Node.js quản lý).
    Script này chỉ:
      1. Đọc toàn bộ sản phẩm từ MySQL.stdshop.products
      2. Build / rebuild ChromaDB vector store để RAG pipeline search ngữ nghĩa.
      3. Tạo các bảng AI (user_events, user_interests, chat_sessions, chat_messages)
         trong MySQL nếu chưa có (không xóa data sản phẩm / đơn hàng).

Chạy: python init_db.py
Yêu cầu: MySQL đang chạy, file .env có DB_HOST / DB_USER / DB_PASSWORD / DB_NAME
"""

import os
import shutil
import mysql.connector
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv

load_dotenv()

# ── Config ──────────────────────────────────────────────────────────────────
CHROMA_PATH = "./chroma_store"
COLLECTION  = "products"

MYSQL_CFG = {
    "host":        os.getenv("DB_HOST",     "localhost"),
    "user":        os.getenv("DB_USER",     "root"),
    "password":    os.getenv("DB_PASSWORD", "123456"),
    "database":    os.getenv("DB_NAME",     "stdshop"),
    "charset":     "utf8mb4",
    "use_unicode": True,
}


# ════════════════════════════════════════════════════════════════════════════
# 1. TẠO CÁC BẢNG AI TRONG MYSQL (nếu chưa có)
# ════════════════════════════════════════════════════════════════════════════
def create_ai_tables():
    """
    Tạo các bảng AI bổ sung vào MySQL stdshop.
    Dùng CREATE TABLE IF NOT EXISTS → an toàn, không xóa data cũ.
    """
    print("[MYSQL] Ket noi MySQL...")
    conn = mysql.connector.connect(**MYSQL_CFG)
    cur  = conn.cursor()

    # Bảng lưu hành vi người dùng (click, view, dwell, scroll, add_cart, purchase)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS user_events (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            user_id     INT          DEFAULT NULL,
            session_id  VARCHAR(120) NOT NULL,
            product_id  INT          NOT NULL,
            event_type  VARCHAR(50)  NOT NULL,
            value       VARCHAR(255) DEFAULT NULL,
            created_at  DATETIME     DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_ue_session  (session_id),
            INDEX idx_ue_user     (user_id),
            INDEX idx_ue_product  (product_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)

    # Bảng điểm quan tâm theo danh mục (tính toán từ user_events)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS user_interests (
            id           INT AUTO_INCREMENT PRIMARY KEY,
            user_id      INT          DEFAULT NULL,
            session_id   VARCHAR(120) DEFAULT NULL,
            category     VARCHAR(100) NOT NULL,
            sub_category VARCHAR(100) NOT NULL DEFAULT '',
            score        FLOAT        DEFAULT 0.0,
            updated_at   DATETIME     DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            UNIQUE KEY uq_interest (user_id, session_id, category, sub_category),
            INDEX idx_ui_session (session_id),
            INDEX idx_ui_user    (user_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)

    # Bảng phiên chat (1 session = 1 cuộc trò chuyện)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id            INT AUTO_INCREMENT PRIMARY KEY,
            user_id       INT          DEFAULT NULL,
            session_token VARCHAR(200) NOT NULL,
            created_at    DATETIME     DEFAULT CURRENT_TIMESTAMP,
            updated_at    DATETIME     DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            UNIQUE KEY uq_token (session_token),
            INDEX idx_cs_user (user_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)

    # Bảng lưu tin nhắn chat
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            session_id  INT          NOT NULL,
            role        ENUM('user','assistant') NOT NULL,
            content     TEXT         NOT NULL,
            intent_tags TEXT         DEFAULT NULL,
            created_at  DATETIME     DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_cm_session (session_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)

    conn.commit()
    cur.close()
    conn.close()
    print("[MYSQL] Da tao xong cac bang AI (user_events, user_interests, chat_sessions, chat_messages).")


# ════════════════════════════════════════════════════════════════════════════
# 2. ĐỌC SẢN PHẨM TỪ MYSQL
# ════════════════════════════════════════════════════════════════════════════
def fetch_products_from_mysql() -> list[dict]:
    """
    Đọc tất cả sản phẩm active từ MySQL.
    MySQL dùng: img, old_price, sold, seller
    → map sang:  image_url, sale_price, sold_count, brand
    để ChromaDB metadata và rag_pipeline nhất quán.
    """
    conn = mysql.connector.connect(**MYSQL_CFG)
    cur  = conn.cursor(dictionary=True)
    cur.execute("""
        SELECT
            id,
            name,
            slug,
            category,
            sub_category,
            seller      AS brand,
            price,
            old_price   AS sale_price,
            stock,
            description,
            img         AS image_url,
            rating,
            sold        AS sold_count
        FROM products
        ORDER BY id ASC
    """)
    rows = cur.fetchall() or []
    cur.close()
    conn.close()
    print(f"[MYSQL] Doc duoc {len(rows)} san pham active (products).")
    return rows


def fetch_listings_from_mysql() -> list[dict]:
    """
    Đọc TẤT CẢ listing thanh lý (mọi status: draft/pending/approved/sold/rejected)
    từ bảng `listings` (do landingAPI.js / Node.js quản lý).
    JOIN users để lấy tên người bán, JOIN listing_images để lấy ảnh đầu tiên.

    Khác với `products`:
      - listings KHÔNG có sub_category, brand riêng → để trống.
      - Có thêm condition_val/condition_label, location, status (rất quan trọng
        để AI biết listing nào đang bán công khai 'approved' vs draft/pending/
        sold/rejected — KHÔNG được tư vấn/bán các listing chưa approved hoặc
        đã sold cho người mua khác).
    """
    conn = mysql.connector.connect(**MYSQL_CFG)
    cur  = conn.cursor(dictionary=True)
    cur.execute("""
        SELECT
            l.id,
            l.title          AS name,
            NULL             AS slug,
            l.category,
            NULL             AS sub_category,
            u.name           AS brand,
            l.price,
            l.old_price      AS sale_price,
            1                AS stock,
            l.description,
            (SELECT li.url FROM listing_images li
             WHERE li.listing_id = l.id
             ORDER BY li.sort_order LIMIT 1) AS image_url,
            0                AS rating,
            0                AS sold_count,
            l.condition_val,
            l.condition_label,
            l.location,
            l.status,
            l.user_id        AS seller_id
        FROM listings l
        LEFT JOIN users u ON u.id = l.user_id
        ORDER BY l.id ASC
    """)
    rows = cur.fetchall() or []
    cur.close()
    conn.close()
    print(f"[MYSQL] Doc duoc {len(rows)} listing thanh ly (tat ca status).")
    return rows


# ════════════════════════════════════════════════════════════════════════════
# 3. BUILD CHROMADB INDEX
# ════════════════════════════════════════════════════════════════════════════
def build_chroma_index(products: list[dict], listings: list[dict] = None):
    """
    Xóa ChromaDB store cũ → tạo lại từ:
      - products  (catalog shop, prefix id 'p_')
      - listings  (thanh lý ngang hàng, prefix id 'l_', MỌI status)
    Mỗi doc có metadata "source" ('product'|'listing') và "status" để
    rag_pipeline lọc đúng (vd: chỉ gợi ý listing đang 'approved' cho người mua).
    """
    print("[CHROMA] Chuan bi ChromaDB...")
    listings = listings or []

    # Xóa store cũ để tránh conflict embedding / stale data
    if os.path.exists(CHROMA_PATH):
        try:
            shutil.rmtree(CHROMA_PATH)
            print("[CHROMA] Da lam sach store cu.")
        except Exception as e:
            print(f"[CHROMA] Khong the xoa store cu: {e}")

    embed_fn = SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False)
    )
    col = chroma_client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    if not products and not listings:
        print("[CHROMA] Khong co san pham/listing de index.")
        return

    docs, ids, metas = [], [], []

    # ── 1. Products (catalog shop) ──────────────────────────────────────
    for p in products:
        pid        = p["id"]
        price      = float(p.get("price") or 0)
        sale_price = float(p.get("sale_price") or 0)
        rating     = float(p.get("rating") or 0)
        sold_count = int(p.get("sold_count") or 0)
        stock      = int(p.get("stock") or 0)

        sale_note = f" (giá sale: {int(sale_price):,}đ)" if sale_price else ""

        doc_text = (
            f"[SHOP] Tên sản phẩm: {p.get('name', '')}\n"
            f"Danh mục: {p.get('category', '')} > {p.get('sub_category', '')}\n"
            f"Thương hiệu / Shop: {p.get('brand', '')}\n"
            f"Giá: {int(price):,}đ{sale_note}\n"
            f"Mô tả: {p.get('description', '')}"
        )

        docs.append(doc_text)
        ids.append(f"p_{pid}")
        metas.append({
            "source":       "product",
            "id":           pid,
            "name":         p.get("name") or "",
            "slug":         p.get("slug") or "",
            "category":     p.get("category") or "",
            "sub_category": p.get("sub_category") or "",
            "brand":        p.get("brand") or "",
            "price":        price,
            "sale_price":   sale_price,
            "stock":        stock,
            "rating":       rating,
            "sold_count":   sold_count,
            "image_url":    p.get("image_url") or "",
            "status":       "approved",  # products luon coi nhu dang ban
        })

    # ── 2. Listings (thanh lý ngang hàng, mọi status) ───────────────────
    for l in listings:
        lid        = l["id"]
        price      = float(l.get("price") or 0)
        sale_price = float(l.get("sale_price") or 0)
        status     = l.get("status") or "pending"

        sale_note = f" (giá cũ: {int(sale_price):,}đ)" if sale_price else ""
        cond_note = f" | Tình trạng: {l.get('condition_label') or l.get('condition_val') or ''}"
        loc_note  = f" | Khu vực: {l.get('location')}" if l.get("location") else ""

        doc_text = (
            f"[THANH LY] Tên sản phẩm: {l.get('name', '')}\n"
            f"Danh mục: {l.get('category', '')}\n"
            f"Người bán: {l.get('brand', '')}\n"
            f"Giá: {int(price):,}đ{sale_note}{cond_note}{loc_note}\n"
            f"Trạng thái: {status}\n"
            f"Mô tả: {l.get('description', '')}"
        )

        docs.append(doc_text)
        ids.append(f"l_{lid}")
        metas.append({
            "source":         "listing",
            "id":             lid,
            "name":           l.get("name") or "",
            "slug":           "",
            "category":       l.get("category") or "",
            "sub_category":   "",
            "brand":          l.get("brand") or "",
            "price":          price,
            "sale_price":     sale_price,
            "stock":          int(l.get("stock") or 0),
            "rating":         0.0,
            "sold_count":     0,
            "image_url":      l.get("image_url") or "",
            "status":         status,
            "condition_val":  l.get("condition_val") or "",
            "location":       l.get("location") or "",
            "seller_id":      l.get("seller_id"),
        })

    col.upsert(documents=docs, ids=ids, metadatas=metas)
    print(f"[CHROMA] Da index {len(products)} san pham (products) + "
          f"{len(listings)} listing (thanh ly) = {len(docs)} doc vao ChromaDB.")


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  STDShop AI — Init DB & ChromaDB Index")
    print("=" * 60)

    # Bước 1: Tạo bảng AI trong MySQL
    create_ai_tables()

    # Bước 2: Đọc sản phẩm từ MySQL (products) + listings (thanh lý)
    products = fetch_products_from_mysql()
    listings = fetch_listings_from_mysql()

    if not products and not listings:
        print("[ERROR] Khong co san pham/listing trong MySQL. Hay chay du_an.sql truoc.")
        return

    # Bước 3: Build ChromaDB (gop ca 2 nguon)
    build_chroma_index(products, listings)

    print("=" * 60)
    print(f"  HOAN TAT! Da index {len(products)} san pham + {len(listings)} listing.")
    print("  Gio co the chay: python app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()