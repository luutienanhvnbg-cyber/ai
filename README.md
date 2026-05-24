# AURA AI — Personalized Shopping Assistant & Recommendation Engine

AURA AI là một hệ thống thương mại điện tử phụ kiện thời trang cao cấp tích hợp **AI Chatbot tìm kiếm hội thoại (Hybrid RAG)** và **Hệ thống gợi ý cá nhân hóa thời gian thực (Behavior-Based Recommendation Engine)** dựa trên hành vi tương tác sâu của người dùng. 

Hệ thống được phát triển bằng **Python (FastAPI)** cho backend và **Vanilla HTML/CSS/JS** cho frontend, mang phong cách thiết kế **Glassmorphism Dark Mode** hiện đại và sang trọng.

---

## ⚡ Các Tính Năng Cốt Lõi

1. **AI Chatbot & Hybrid RAG (Truy vấn Ý định lai)**:
   - **Intent Extraction**: Sử dụng Google Gemini 2.5 Flash để trích xuất ý định của khách hàng thành cấu trúc JSON bộ lọc (`price_max`, `material`, `category`, v.v.).
   - **SQLite & Full-Text Search (FTS5)**: Truy vấn chính xác dữ liệu trong micro-giây. Tự động **nới lỏng bộ lọc (Relaxed Fallback)** nếu không có sản phẩm khớp hoàn toàn.
   - **Semantic Search**: Sử dụng **ChromaDB** kết hợp mô hình `sentence-transformers` để tìm kiếm sản phẩm theo ngữ nghĩa nếu câu chat mang tính mô tả trừu tượng (ví dụ: *"phụ kiện lấp lánh sang trọng đeo đi tiệc"*).
2. **Real-time SSE Streaming (Truyền dữ liệu thời gian thực)**:
   - Sử dụng **Server-Sent Events (SSE)** thông qua FastAPI `StreamingResponse` để truyền chữ từ Gemini về trình duyệt theo cơ chế "word-by-word" (tốc độ hiển thị ban đầu **<500ms**).
   - Tự động tích hợp bộ phân tách **Markdown Regex Parser** ở phía client để kết xuất chữ đậm, chữ nghiêng, danh sách dấu chấm tròn neon và liên kết sản phẩm trực quan thời gian thực.
3. **Behavioral Telemetry (Đo lường hành vi sâu)**:
   - Theo dõi hành vi ngầm của khách hàng như thời gian dừng xem chi tiết (`view_duration` tính theo giây) và chiều sâu cuộn trang (`scroll_depth` tính theo tỷ lệ phần trăm) để tự động tính điểm sở thích (`user_interests`).
4. **3-Stage Recommendation Engine (Gợi ý 3 tầng)**:
   - **Tầng 1 (Generation)**: Thu thập ứng viên từ top danh mục yêu thích, xu hướng nổi bật (`Trending`) và sản phẩm bổ trợ bổ sung cho giỏ hàng.
   - **Tầng 2 (Ranking)**: Xếp hạng ứng viên bằng công thức tổng hợp:  
     $$\text{Score} = 0.4 \times \text{Affinity} + 0.3 \times \text{Similarity} + 0.2 \times \text{Cross-Sell} + 0.1 \times \text{Trending}$$
   - **Tầng 3 (Temporal Boost)**: Tăng ngay lập tức $+0.5$ điểm xếp hạng thời gian thực cho các sản phẩm cùng nhóm nếu phát hiện người dùng vừa tương tác với danh mục đó trong **30 giây qua**.
5. **Persona Simulator Deck & Developer HUD**:
   - Cho phép mô phỏng nhanh 5 chân dung khách hàng đặc trưng (Cold Start, Session Only, Cart Only, Purchase VIP, Hybrid VIP) chỉ bằng 1-click để kiểm chứng khả năng thích nghi của hệ thống gợi ý.
   - Cung cấp bảng **DEBUG LOG HUD** trực quan hóa các phép tính điểm sở thích và dòng sự kiện truyền nhận thời gian thực.

---

## 🏗️ Kiến Trúc Hệ Thống

```mermaid
graph TD
    User([Giao diện Web Client]) -->|1. Event Telemetry: dwell_time, scroll, click| EventAPI[Event Tracking API]
    User -->|2. Chat Query| ChatAPI[Chatbot API]
    User -->|3. Catalog / Cart / Sim Persona| ShopAPI[Store & Simulator API]

    EventAPI -->|Ghi nhận logs| EventLog[(SQLite: user_events)]
    EventLog -->|Tự động tính toán điểm| Scoring[Interest Scoring Engine]
    Scoring -->|Lưu điểm số sở thích| Interests[(SQLite: user_interests)]

    ChatAPI -->|Trích xuất bộ lọc| GeminiIntent[Gemini Intent Extractor]
    GeminiIntent -->|JSON Filters| SQLiteFilter[SQL DB Query]
    SQLiteFilter -->|Candidates| GeminiReason[Gemini Sales Reasoning]
    GeminiReason -->|SSE Stream| User

    ShopAPI -->|Tải Persona giả lập| EventLog
    ShopAPI -->|Mua hàng/Thanh toán| ShopDB[(SQLite: shop.db)]

    ShopAPI -->|Tải gợi ý| RecEngine[3-Stage Rec Engine]
    Interests -->|Đọc điểm sở thích| RecEngine
    ShopDB -->|Đọc kho sản phẩm| RecEngine
    RecEngine -->|Tầng 1: Generation| RecEngine
    RecEngine -->|Tầng 2: Composite Ranking| RecEngine
    RecEngine -->|Tầng 3: Temporal Boost| RecEngine
    RecEngine -->|Trả về danh mục cá nhân hóa| User
```

---

## ⚙️ Hướng Dẫn Cài Đặt & Chạy Chương Trình

### 1. Yêu cầu hệ thống
- Python 3.10 trở lên.
- Trình duyệt web hiện đại hỗ trợ JS `ReadableStream` (Chrome, Edge, Firefox, Safari).

### 2. Các bước thiết lập

**Bước 1: Clone dự án và truy cập thư mục dự án**
```bash
git clone https://github.com/Quang1711-205/ChatbotAI-E-commerce.git
cd ChatbotAI-E-commerce
```

**Bước 2: Cài đặt các thư viện phụ thuộc**
```bash
pip install -r requirements.txt
```

**Bước 3: Cấu hình khóa Gemini API Key**
Tạo file `.env` nằm ở thư mục gốc của dự án và điền khóa API của bạn vào:
```env
GEMINI_API_KEY=Khóa_API_Gemini_Của_Bạn
```
*(Nếu không điền khóa API, hệ thống sẽ tự động kích hoạt chế độ **Simulated AI** để mô phỏng phản hồi mượt mà mà không cần gọi API thực tế).*

**Bước 4: Khởi tạo Cơ sở dữ liệu & Vector Embeddings**
Chạy script khởi tạo để tạo file SQLite `shop.db`, nạp sẵn 48 sản phẩm chất lượng cao và xây dựng cơ sở dữ liệu Vector trên ChromaDB:
```bash
python init_db.py
```

**Bước 5: Khởi động máy chủ**
```bash
python app.py
```

Sau khi máy chủ khởi động thành công, hãy mở trình duyệt và truy cập:
👉 **[http://localhost:8000](http://localhost:8000)**

---

## 🔌 Chi Tiết Danh Sách API (API Reference)

Toàn bộ các API của hệ thống đều sử dụng tiền tố `/api`. Dưới đây là đặc tả chi tiết của từng endpoint:

### 1. Nhóm API Trò Chuyện & AI RAG

#### 🟢 POST `/api/chat`
Cổng kết nối AI chính của shop. Hỗ trợ truyền dữ liệu thời gian thực (SSE Streaming) qua giao thức Event Stream.

- **Request Body** (`application/json`):
  ```json
  {
    "query": "Tôi muốn mua vòng tay bạc dưới 200k tặng bạn gái",
    "user_id": 1,
    "session_token": "session-123456"
  }
  ```
- **Response Format (text/event-stream)**:
  Stream trả về các dòng chữ bắt đầu bằng `data: ` chứa chuỗi JSON mã hóa. Có 3 loại sự kiện chính:
  
  1. **Sự kiện `metadata` (Gửi đầu tiên)**:
     ```json
     {
       "type": "metadata",
       "filters": {
         "category": "trang suc nu",
         "sub_category": "vong tay",
         "material": "Bạc",
         "price_max": 200000.0,
         "purpose": "quà tặng",
         "style": null,
         "keyword": null
       },
       "retrieved": [ ...danh sách 3-5 sản phẩm thô tìm thấy từ SQLite... ],
       "user_segment": "VIP",
       "session_id": 12
     }
     ```
  2. **Sự kiện `text` (Stream chữ liên tục)**:
     ```json
     {
       "type": "text",
       "content": "Chào bạn! Mình có tìm thấy chiếc "
     }
     ```
  3. **Sự kiện `done` (Báo hiệu kết thúc)**:
     ```json
     {
       "type": "done"
     }
     ```

---

### 2. Nhóm API Cửa Hàng & Kho Sản Phẩm

#### 🟢 GET `/api/products`
Lấy danh sách sản phẩm trong kho, có hỗ trợ lọc nhanh theo danh mục lớn hoặc danh mục phụ.

- **Query Parameters**:
  - `category` (optional, string): `"trang suc nu"` hoặc `"phu kien nu"`.
  - `sub_category` (optional, string): `"vong tay"`, `"bong tai"`, `"day chuyen"`, `"nhan"`, `"phu kien toc"`, `"kinh mat"`.
- **Response** (`200 OK`):
  ```json
  [
    {
      "id": 1,
      "name": "Bông tai ngọc trai tự nhiên bạc 925",
      "category": "trang suc nu",
      "sub_category": "bong tai",
      "price": 180000.0,
      "sale_price": null,
      "material": "Ngọc trai",
      "image_url": "https://images.pexels.com/photos/...",
      "rating": 4.8,
      "sold_count": 92,
      "is_active": 1
    }
  ]
  ```

#### 🟢 GET `/api/products/{product_id}`
Lấy thông tin chi tiết của một sản phẩm cụ thể. **Tự động kích hoạt ghi nhận sự kiện `view_product` để cá nhân hóa.**

- **Path Parameters**:
  - `product_id` (integer): ID sản phẩm cần truy vấn.
- **Query Parameters**:
  - `session_token` (optional, string): Token phiên để liên kết hành vi xem hàng.
  - `user_id` (optional, integer): ID người dùng nếu đã đăng nhập.
- **Response** (`200 OK`):
  Chi tiết thông số kỹ thuật sản phẩm (màu sắc, mô tả, xuất xứ, bảo hành, tồn kho).

---

### 3. Nhóm API Theo Dõi Hành Vi (Telemetry & Scoring)

#### 🟢 POST `/api/events`
Ghi nhận các tương tác ẩn hoặc hiện của người dùng để tính toán điểm sở thích theo thời gian thực.

- **Request Body** (`application/json`):
  ```json
  {
    "session_id": "session-123456",
    "user_id": 1,
    "product_id": 25,
    "event_type": "view_duration",
    "value": "12.5"
  }
  ```
- **Các loại sự kiện (`event_type`) và Trọng số tăng điểm (`Affinity Weights`)**:
  - `view_product`: Xem thẻ sản phẩm ($+0.5$).
  - `view_duration`: Thời gian dừng lại xem chi tiết ($+0.05$ điểm mỗi giây, tối đa $+2.0$). *Truyền số giây vào trường `value`*.
  - `scroll_depth`: Độ sâu cuộn trang chi tiết ($+0.005$ điểm mỗi %, tối đa $+0.5$). *Truyền phần trăm cuộn (0-100) vào trường `value`*.
  - `open_comments`: Bấm đọc đánh giá bình luận của sản phẩm ($+1.0$).
  - `add_cart`: Thêm sản phẩm vào giỏ hàng ($+3.0$).
  - `purchase`: Mua hàng thành công ($+5.0$).
- **Response** (`200 OK`):
  ```json
  {
    "status": "success",
    "increment": 0.625
  }
  ```

---

### 4. Nhóm API Cá Nhân Hóa & Đề Xuất

#### 🟢 GET `/api/recommendations`
Lấy danh sách sản phẩm gợi ý cá nhân hóa thời gian thực (đã qua thuật toán lọc 3 tầng và bổ trợ thời gian thực).

- **Query Parameters**:
  - `session_token` (string, required): Phiên hiện tại của khách hàng.
  - `user_id` (optional, integer): ID người dùng nếu đã đăng nhập.
  - `limit` (optional, integer, default=8): Số lượng gợi ý muốn lấy.
- **Response** (`200 OK`):
  Danh sách sản phẩm được sắp xếp theo điểm số gợi ý giảm dần. Mỗi sản phẩm đi kèm một trường ẩn `_score_breakdown` phân rã chi tiết thuật toán phục vụ cho bảng Debug HUD:
  ```json
  [
    {
      "id": 2,
      "name": "Nhẫn titan xích xoay cá tính",
      "price": 85000.0,
      "score": 1.25,
      "_score_breakdown": {
        "affinity": 1.0,
        "similarity": 0.5,
        "purchase_match": 0.0,
        "trending": 0.7,
        "realtime_boost": true
      }
    }
  ]
  ```

---

### 5. Nhóm API Giỏ Hàng & Đặt Hàng (Shopping Cart & Order)

#### 🟢 GET `/api/cart`
Lấy danh sách sản phẩm hiện có trong giỏ hàng của người dùng.

- **Query Parameters**:
  - `user_id` (integer, required): ID người dùng.

#### 🟢 POST `/api/cart`
Thêm sản phẩm vào giỏ hàng. **Tự động kích hoạt sự kiện `add_cart` ($+3.0$ điểm sở thích).**

- **Request Body** (`application/json`):
  ```json
  {
    "user_id": 1,
    "product_id": 12,
    "quantity": 1
  }
  ```

#### 🟢 DELETE `/api/cart/{product_id}`
Xóa sản phẩm khỏi giỏ hàng.

- **Path Parameters**:
  - `product_id` (integer): ID sản phẩm cần xóa.
- **Query Parameters**:
  - `user_id` (integer, required): ID người dùng.

#### 🟢 POST `/api/checkout`
Giả lập đặt hàng và thanh toán giỏ hàng hiện tại. Chuyển đổi giỏ hàng sang trạng thái hóa đơn hoàn thành, **tự động kích hoạt sự kiện `purchase` ($+5.0$ điểm sở thích cho mỗi món đồ).**

- **Request Body** (`application/json`):
  ```json
  {
    "user_id": 1
  }
  ```
- **Response** (`200 OK`):
  ```json
  {
    "status": "success",
    "order_id": 5,
    "total": 350000.0
  }
  ```

---

### 6. Nhóm API Giả Lập & Demo (Simulator Deck)

#### 🟢 POST `/api/simulate`
Nạp/Đè nhanh hành vi giả lập cho từng loại Persona vào cơ sở dữ liệu để kiểm nghiệm tính thích ứng thời gian thực của bộ gợi ý.

- **Request Body** (`application/json`):
  ```json
  {
    "persona": "cold_start | session_only | cart_only | purchase_history | hybrid",
    "user_id": 1,
    "session_id": "session-123456"
  }
  ```
- **Các kịch bản giả lập (`persona`)**:
  - `cold_start`: Xóa sạch lịch sử và điểm số. Đưa người dùng về trạng thái mặc định của khách mới.
  - `session_only`: Giả lập xem các mẫu nhẫn titan, xem lâu và đọc review nhẫn.
  - `cart_only`: Thêm kẹp tóc càng cua và dây scrunchie lụa vào giỏ hàng.
  - `purchase_history`: Tạo 2 đơn hàng ngọc trai cao cấp trị giá 500,000đ trong quá khứ $\rightarrow$ nâng cấp phân khúc lên **VIP**.
  - `hybrid`: Đã mua kính phi công mạ vàng $\rightarrow$ đang có sẵn Nhẫn tỳ hưu trong giỏ hàng $\rightarrow$ vừa click xem Vòng tay trầm hương.
- **Response** (`200 OK`):
  Trả về hồ sơ cá nhân hóa mới (`new_context`) để cập nhật tức thì lên giao diện.

#### 🟢 GET `/api/users`
Lấy danh sách 5 người dùng giả lập mặc định đã được seed sẵn trong hệ thống phục vụ chuyển đổi Persona.

---

## 🎨 Cấu Trúc Mã Nguồn (Directory Layout)

```text
c:\AI-WebBanHang\
├── chroma_store/           # Cơ sở dữ liệu Vector của ChromaDB chứa embeddings sản phẩm
├── static/                 # Thư mục chứa giao diện tĩnh phía Client
│   ├── index.html          # Cấu trúc giao diện Web (Chat, Catalog, HUD, Cart)
│   ├── index.css           # Cấu trúc Design System (Frosted glass, Animations)
│   └── index.js            # Trình theo dõi hành vi client và Streaming reader
├── .env                    # File biến môi trường chứa khóa GEMINI_API_KEY
├── app.py                  # FastAPI server controller định nghĩa toàn bộ APIs
├── init_db.py              # Script tạo bảng SQLite, seed 48 sản phẩm và build embeddings
├── rag_pipeline.py         # Trái tim của dự án chứa thuật toán RAG Chat và gợi ý 3 tầng
├── requirements.txt        # Danh sách thư viện phụ thuộc của dự án
└── shop.db                 # Cơ sở dữ liệu SQLite chứa catalog và logs tương tác
```

---

## 🛡️ Giấy Phép & Đóng Góp
Dự án được phân phối dưới giấy phép nội bộ phục vụ mục đích nghiên cứu phát triển và đồ án công nghệ xuất sắc. Mọi đóng góp chỉnh sửa vui lòng tạo Pull Request qua nhánh chính của kho chứa.
