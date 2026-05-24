"""
FastAPI Server — AI Shopping Assistant & Behavioral Recommendation API
======================================================================
Exposes endpoints for chat, events logging, recommendations, cart, checkout,
and a dynamic user behavior simulator. Serves frontend assets.
"""
from fastapi import FastAPI, HTTPException, Body, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import sqlite3
import os
import uuid
from typing import Optional, List

# Nhập các hàm cốt lõi từ pipeline
import rag_pipeline

app = FastAPI(
    title="AI Shopping Assistant API",
    description="Backend API hỗ trợ AI Chatbot RAG và Hệ thống gợi ý cá nhân hóa thời gian thực",
    version="1.0.0"
)

# Cấu hình CORS để giao tiếp mượt mà với frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "shop.db"

def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ════════════════════════════════════════════════════════════════════════
# PYDANTIC SCHEMAS
# ════════════════════════════════════════════════════════════════════════
class ChatRequest(BaseModel):
    query: str
    user_id: Optional[int] = None
    session_token: Optional[str] = None

class EventRequest(BaseModel):
    session_id: str
    user_id: Optional[int] = None
    product_id: int
    event_type: str
    value: Optional[str] = None

class CartAddRequest(BaseModel):
    user_id: int
    product_id: int
    quantity: int = 1

class CheckoutRequest(BaseModel):
    user_id: int

class SimulationRequest(BaseModel):
    persona: str # cold_start | session_only | cart_only | purchase_history | hybrid
    user_id: int
    session_id: str


# ════════════════════════════════════════════════════════════════════════
# STORE APIS (Catalog, Details, Cart, Checkout)
# ════════════════════════════════════════════════════════════════════════
@app.get("/api/products")
def get_products(category: Optional[str] = None, sub_category: Optional[str] = None):
    """Lấy danh mục sản phẩm."""
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=500, detail="Database chua khoi tao. Hay chay python init_db.py")
        
    conn = _get_conn()
    query = "SELECT * FROM products WHERE is_active = 1"
    params = []
    
    if category:
        # Chuyển đổi tên để so khớp không dấu đơn giản
        query += " AND category = ?"
        params.append(category.lower())
    if sub_category:
        query += " AND sub_category = ?"
        params.append(sub_category.lower())
        
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/products/{product_id}")
def get_product_detail(product_id: int, session_token: Optional[str] = None, user_id: Optional[int] = None):
    """Lấy chi tiết sản phẩm và tự động ghi nhận sự kiện view_product."""
    conn = _get_conn()
    row = conn.execute("SELECT * FROM products WHERE id = ? AND is_active = 1", (product_id,)).fetchone()
    
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Khong tim thay san pham")
        
    p = dict(row)
    conn.close()
    
    # Tự động log sự kiện xem hàng (view_product) nếu có phiên
    if session_token:
        rag_pipeline.log_behavioral_event(
            session_id=session_token,
            user_id=user_id,
            product_id=product_id,
            event_type="view_product"
        )
        
    return p


@app.get("/api/cart")
def get_cart(user_id: int):
    """Lấy thông tin giỏ hàng của user."""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT p.id, p.name, p.price, p.sale_price, ci.quantity, p.image_url, p.category, p.sub_category
        FROM cart_items ci
        JOIN products p ON p.id = ci.product_id
        WHERE ci.user_id = ? AND p.is_active = 1
    """, (user_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/api/cart")
def add_to_cart(req: CartAddRequest):
    """Thêm sản phẩm vào giỏ hàng và tự động cập nhật Interest Score."""
    conn = _get_conn()
    try:
        # Kiểm tra sản phẩm tồn tại
        p = conn.execute("SELECT id FROM products WHERE id = ?", (req.product_id,)).fetchone()
        if not p:
            raise HTTPException(status_code=404, detail="San pham khong ton tai")
            
        # Kiểm tra xem sản phẩm đã có trong giỏ chưa
        existing = conn.execute(
            "SELECT quantity FROM cart_items WHERE user_id = ? AND product_id = ?",
            (req.user_id, req.product_id)
        ).fetchone()
        
        if existing:
            conn.execute(
                "UPDATE cart_items SET quantity = quantity + ? WHERE user_id = ? AND product_id = ?",
                (req.quantity, req.user_id, req.product_id)
            )
        else:
            conn.execute(
                "INSERT INTO cart_items (user_id, product_id, quantity) VALUES (?, ?, ?)",
                (req.user_id, req.product_id, req.quantity)
            )
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Loi: {str(e)}")
    finally:
        conn.close()

    # Log sự kiện add_cart để cập nhật điểm cá nhân hóa
    # Tạo session_token giả cho sự kiện
    session_token = f"sim-session-{req.user_id}"
    rag_pipeline.log_behavioral_event(
        session_id=session_token,
        user_id=req.user_id,
        product_id=req.product_id,
        event_type="add_cart"
    )
    
    return {"status": "success", "message": "Da them vao gio hang"}


@app.delete("/api/cart/{product_id}")
def remove_from_cart(product_id: int, user_id: int):
    """Xóa sản phẩm khỏi giỏ hàng."""
    conn = _get_conn()
    conn.execute(
        "DELETE FROM cart_items WHERE user_id = ? AND product_id = ?",
        (user_id, product_id)
    )
    conn.commit()
    conn.close()
    return {"status": "success", "message": "Da xoa khoi gio hang"}


@app.post("/api/checkout")
def checkout(req: CheckoutRequest):
    """
    Thực hiện thanh toán giả lập giỏ hàng hiện tại:
    Tạo đơn hàng completed, chuyển cart_items sang order_items,
    và tự động ghi nhận sự kiện purchase để cập nhật điểm sở thích.
    """
    conn = _get_conn()
    cart_items = conn.execute("""
        SELECT p.id, p.price, p.sale_price, ci.quantity
        FROM cart_items ci
        JOIN products p ON p.id = ci.product_id
        WHERE ci.user_id = ?
    """, (req.user_id,)).fetchall()
    
    if not cart_items:
        conn.close()
        raise HTTPException(status_code=400, detail="Gio hang trong rỗng")

    # Tính tổng giá trị đơn hàng
    total_amount = 0.0
    for item in cart_items:
        price = item["sale_price"] if item["sale_price"] and item["sale_price"] > 0 else item["price"]
        total_amount += price * item["quantity"]

    try:
        # 1. Tạo đơn hàng mới
        cur = conn.execute(
            "INSERT INTO orders (user_id, total_amount, status) VALUES (?, ?, 'completed')",
            (req.user_id, total_amount)
        )
        order_id = cur.lastrowid

        # 2. Tạo các mặt hàng chi tiết trong đơn hàng & log sự kiện purchase
        for item in cart_items:
            price = item["sale_price"] if item["sale_price"] and item["sale_price"] > 0 else item["price"]
            conn.execute("""
                INSERT INTO order_items (order_id, product_id, quantity, unit_price)
                VALUES (?, ?, ?, ?)
            """, (order_id, item["id"], item["quantity"], price))
            
            # Ghi nhận sự kiện mua hàng để cập nhật Interest Score
            rag_pipeline.log_behavioral_event(
                session_id=f"sim-session-{req.user_id}",
                user_id=req.user_id,
                product_id=item["id"],
                event_type="purchase"
            )

        # 3. Làm sạch giỏ hàng
        conn.execute("DELETE FROM cart_items WHERE user_id = ?", (req.user_id,))
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Thanh toan that bai: {str(e)}")
    finally:
        conn.close()

    return {"status": "success", "order_id": order_id, "total": total_amount}


# ════════════════════════════════════════════════════════════════════════
# CORE ENGINE APIS
# ════════════════════════════════════════════════════════════════════════
@app.post("/api/chat")
def chat_gateway(req: ChatRequest):
    """
    Cổng chat AI chính của shop hỗ trợ TRUYỀN DỮ LIỆU THỜI GIAN THỰC (Streaming).
    Nhận câu hỏi tự do, trích xuất ý định, tìm kiếm DB, tư vấn cá nhân hóa và stream câu trả lời.
    """
    try:
        generator = rag_pipeline.rag_chat_stream(
            user_query=req.query,
            user_id=req.user_id,
            session_token=req.session_token
        )
        return StreamingResponse(generator, media_type="text/event-stream")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/events")
def log_event(req: EventRequest):
    """Endpoint nhận sự kiện dwell_time, scroll, click của user."""
    score_increment = rag_pipeline.log_behavioral_event(
        session_id=req.session_id,
        user_id=req.user_id,
        product_id=req.product_id,
        event_type=req.event_type,
        value=req.value
    )
    return {
        "status": "success", 
        "increment": round(score_increment, 3)
    }


@app.get("/api/recommendations")
def get_recommendations(session_token: str, user_id: Optional[int] = None, limit: int = 8):
    """Endpoint trả về gợi ý sản phẩm cá nhân hóa thời gian thực (3 tầng)."""
    recs = rag_pipeline.get_personalized_recommendations(
        session_id=session_token,
        user_id=user_id,
        limit=limit
    )
    return recs


@app.get("/api/users")
def get_users_list():
    """Lấy danh sách người dùng giả lập để demo."""
    conn = _get_conn()
    rows = conn.execute("SELECT id, name, email FROM users").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ════════════════════════════════════════════════════════════════════════
# BEHAVIORAL SIMULATOR ENGINE (Mấu chốt của Demo Cá Nhân Hóa)
# ════════════════════════════════════════════════════════════════════════
@app.post("/api/simulate")
def simulate_behavior(req: SimulationRequest):
    """
    Tải hành vi giả lập cho từng loại Persona vào DB để kiểm nghiệm hệ thống gợi ý.
    Tự động ghi đè hành vi cũ để kiểm nghiệm tính thích nghi realtime.
    """
    user_id = req.user_id
    session_id = req.session_id
    
    conn = _get_conn()
    try:
        # Xoá sạch toàn bộ dấu vết cũ để demo thích nghi nhanh
        conn.execute("DELETE FROM user_events WHERE user_id = ? OR session_id = ?", (user_id, session_id))
        conn.execute("DELETE FROM user_interests WHERE user_id = ? OR session_id = ?", (user_id, session_id))
        conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))
        
        # Xóa các đơn hàng cũ để khởi tạo lại
        conn.execute("""
            DELETE FROM order_items WHERE order_id IN (
                SELECT id FROM orders WHERE user_id = ?
            )
        """, (user_id,))
        conn.execute("DELETE FROM orders WHERE user_id = ?", (user_id,))
        conn.commit()
    except Exception as e:
        conn.rollback()
        conn.close()
        raise HTTPException(status_code=500, detail=f"Khong the reset du lieu: {str(e)}")

    try:
        # ── CASE 1: COLD START (Khách Mới tinh) ──
        if req.persona == "cold_start":
            # Không thêm bất kỳ log nào, hệ thống tự động trả về Cold Start
            pass

        # ── CASE 2: SESSION ONLY (Người xem có hành vi lướt) ──
        elif req.persona == "session_only":
            # Giả lập lướt xem các mẫu nhẫn titan cá tính
            # Nhẫn titan xích xoay (ID=27), Nhẫn hở mặt cười (ID=29)
            # Log xem 25s, 40s và click đọc reviews
            
            # SP 27: Nhẫn xích xoay
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 27, 'view_product', NULL)", (user_id, session_id))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 27, 'view_duration', '45')", (user_id, session_id))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 27, 'open_comments', NULL)", (user_id, session_id))
            
            # SP 29: Nhẫn hở mặt cười
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 29, 'view_product', NULL)", (user_id, session_id))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 29, 'view_duration', '20')", (user_id, session_id))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 29, 'scroll_depth', '80')", (user_id, session_id))

        # ── CASE 3: CART ONLY (Thêm vào giỏ nhưng chưa mua) ──
        elif req.persona == "cart_only":
            # Giả lập xem kẹp tóc (ID=33) và set 5 buộc tóc lụa (ID=35)
            # Sau đó thêm vào giỏ hàng
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 33, 'view_product', NULL)", (user_id, session_id))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 35, 'view_product', NULL)", (user_id, session_id))
            
            # Thêm vào bảng cart_items
            conn.execute("INSERT INTO cart_items (user_id, product_id, quantity) VALUES (?, 33, 1)", (user_id,))
            conn.execute("INSERT INTO cart_items (user_id, product_id, quantity) VALUES (?, 35, 2)", (user_id,))
            
            # Ghi nhận log sự kiện add_cart để tính Interest Score ngay
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 33, 'add_cart', NULL)", (user_id, session_id))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 35, 'add_cart', NULL)", (user_id, session_id))

        # ── CASE 4: PURCHASE HISTORY (Khách quen / VIP order cao) ──
        elif req.persona == "purchase_history":
            # Giả lập từng mua ngọc trai cao cấp (Dây chuyền ngọc trai nước ngọt ID=19 - Giá 320,000đ)
            # Và bông tai ngọc trai tự nhiên (ID=11 - Giá 180,000đ)
            
            # Đơn hàng 1
            cur = conn.execute("INSERT INTO orders (user_id, total_amount, status) VALUES (?, 320000, 'completed')", (user_id,))
            order_id = cur.lastrowid
            conn.execute("INSERT INTO order_items (order_id, product_id, quantity, unit_price) VALUES (?, 19, 1, 320000)", (order_id,))
            
            # Đơn hàng 2
            cur = conn.execute("INSERT INTO orders (user_id, total_amount, status) VALUES (?, 180000, 'completed')", (user_id,))
            order_id = cur.lastrowid
            conn.execute("INSERT INTO order_items (order_id, product_id, quantity, unit_price) VALUES (?, 11, 1, 180000)", (order_id,))

            # Ghi nhận log sự kiện purchase cho các sản phẩm
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 19, 'purchase', NULL)", (user_id, session_id))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 11, 'purchase', NULL)", (user_id, session_id))

        # ── CASE 5: HYBRID VIP (Đã mua VIP + Giỏ hàng đang active) ──
        elif req.persona == "hybrid":
            # Đã từng mua: Kính mát Aviator mạ vàng cổ điển (ID=47 - Giá 150,000đ)
            cur = conn.execute("INSERT INTO orders (user_id, total_amount, status) VALUES (?, 150000, 'completed')", (user_id,))
            order_id = cur.lastrowid
            conn.execute("INSERT INTO order_items (order_id, product_id, quantity, unit_price) VALUES (?, 47, 1, 150000)", (order_id,))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 47, 'purchase', NULL)", (user_id, session_id))

            # Giỏ hàng hiện tại: Nhẫn tỳ hưu chiêu tài (ID=31 - Giá 110,000đ)
            conn.execute("INSERT INTO cart_items (user_id, product_id, quantity) VALUES (?, 31, 1)", (user_id,))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 31, 'add_cart', NULL)", (user_id, session_id))
            
            # Đồng thời vừa mới click xem: Vòng tay trầm hương phong thủy (ID=7) 10 giây trước
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 7, 'view_product', NULL)", (user_id, session_id))
            conn.execute("INSERT INTO user_events (user_id, session_id, product_id, event_type, value) VALUES (?, ?, 7, 'view_duration', '30')", (user_id, session_id))

        conn.commit()
    except Exception as e:
        conn.rollback()
        conn.close()
        raise HTTPException(status_code=500, detail=f"Simulate that bai: {str(e)}")

    # ── ĐỒNG BỘ/TÍNH TOÁN LẠI INTEREST SCORE TỪ BẢN GHI SỰ KIỆN GIẢ LẬP VỪA TẠO ──
    try:
        # Lấy tất cả events vừa tạo
        events = conn.execute("SELECT product_id, event_type, value FROM user_events WHERE user_id = ? OR session_id = ?", (user_id, session_id)).fetchall()
        
        # Cộng dồn điểm quan tâm vào user_interests một cách tự nhiên bằng thuật toán log_behavioral_event
        # (Xóa sạch user_interests trước đó đã được thực hiện ở trên)
        for ev in events:
            # Gọi ngầm log_behavioral_event để tự phân rã và tính điểm
            rag_pipeline.log_behavioral_event(
                session_id=session_id,
                user_id=user_id,
                product_id=ev["product_id"],
                event_type=ev["event_type"],
                value=ev["value"]
            )
    except Exception as e:
        print(f"[RECALCULATE ERROR] Khong the tu dong tinh lai diem: {str(e)}")
    finally:
        conn.close()

    # Trả về context mới nhất sau khi giả lập thành công
    new_ctx = rag_pipeline.get_user_context(user_id, session_id)
    return {
        "status": "success",
        "message": f"Da thiet lap hanh vi gia lap cho persona: {req.persona}",
        "new_context": new_ctx
    }


# ════════════════════════════════════════════════════════════════════════
# STATIC FILES SERVING & ENTRYPOINT
# ════════════════════════════════════════════════════════════════════════
# Mount thư mục static để phục vụ giao diện web
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    # Chạy server ở cổng 8000
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
