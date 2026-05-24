"""
Tạo database SQLite + tất cả bảng cần thiết + seed dữ liệu mẫu
48 sản phẩm thật — 6 danh mục × 8 SP — ảnh Pexels CDN thật
Đồng thời index toàn bộ sản phẩm vào ChromaDB.
Chạy: python init_db.py
⚠️ Script này XÓA SẠCH database cũ và Chroma store cũ trước khi tạo lại.
"""
import sqlite3
import os
import shutil
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DB_PATH     = "shop.db"
CHROMA_PATH = "./chroma_store"
COLLECTION  = "products"

def create_tables(cur):
    # Xoá bảng cũ nếu có
    cur.execute("DROP TABLE IF EXISTS user_interests")
    cur.execute("DROP TABLE IF EXISTS user_events")
    cur.execute("DROP TABLE IF EXISTS order_items")
    cur.execute("DROP TABLE IF EXISTS orders")
    cur.execute("DROP TABLE IF EXISTS cart_items")
    cur.execute("DROP TABLE IF EXISTS chat_messages")
    cur.execute("DROP TABLE IF EXISTS chat_sessions")
    cur.execute("DROP TABLE IF EXISTS products")
    cur.execute("DROP TABLE IF EXISTS users")

    cur.execute("""
    CREATE TABLE users (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT    NOT NULL,
        email       TEXT    UNIQUE NOT NULL,
        phone       TEXT,
        gender      TEXT    CHECK(gender IN ('male','female','other','unknown')) DEFAULT 'unknown',
        birth_year  INTEGER,
        created_at  TEXT    DEFAULT (datetime('now'))
    )""")

    cur.execute("""
    CREATE TABLE user_events (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id     INTEGER REFERENCES users(id),
        session_id  TEXT    NOT NULL,
        product_id  INTEGER REFERENCES products(id),
        event_type  TEXT    NOT NULL,
        value       TEXT, -- Có thể lưu dwell time (giây), scroll percentage, từ khoá search...
        created_at  TEXT    DEFAULT (datetime('now'))
    )""")

    cur.execute("""
    CREATE TABLE user_interests (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id       INTEGER REFERENCES users(id),
        session_id    TEXT,
        category      TEXT    NOT NULL,
        sub_category  TEXT    NOT NULL,
        score         REAL    DEFAULT 0.0,
        updated_at    TEXT    DEFAULT (datetime('now')),
        UNIQUE(user_id, session_id, category, sub_category)
    )""")

    cur.execute("""
    CREATE TABLE products (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        name            TEXT    NOT NULL,
        slug            TEXT    NOT NULL UNIQUE,
        category        TEXT    NOT NULL,
        sub_category    TEXT,
        brand           TEXT,
        price           REAL    NOT NULL,
        sale_price      REAL,
        stock           INTEGER NOT NULL DEFAULT 0,
        description     TEXT,
        material        TEXT,
        color           TEXT,
        size_info       TEXT,
        origin          TEXT,
        warranty        TEXT,
        image_url       TEXT,
        rating          REAL    DEFAULT 0,
        review_count    INTEGER DEFAULT 0,
        sold_count      INTEGER DEFAULT 0,
        is_active       INTEGER DEFAULT 1,
        tags            TEXT, -- Lưu dưới dạng chuỗi các tags ngăn cách bởi dấu phẩy, ví dụ: 'bạc,quà tặng,thời trang'
        created_at      TEXT    DEFAULT (datetime('now'))
    )""")

    cur.execute("""
    CREATE TABLE orders (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id      INTEGER NOT NULL REFERENCES users(id),
        status       TEXT    DEFAULT 'completed',
        total_amount REAL    NOT NULL,
        created_at   TEXT    DEFAULT (datetime('now'))
    )""")

    cur.execute("""
    CREATE TABLE order_items (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id   INTEGER NOT NULL REFERENCES orders(id),
        product_id INTEGER NOT NULL REFERENCES products(id),
        quantity   INTEGER NOT NULL DEFAULT 1,
        unit_price REAL    NOT NULL
    )""")

    cur.execute("""
    CREATE TABLE cart_items (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id    INTEGER NOT NULL REFERENCES users(id),
        product_id INTEGER NOT NULL REFERENCES products(id),
        quantity   INTEGER NOT NULL DEFAULT 1,
        added_at   TEXT    DEFAULT (datetime('now')),
        UNIQUE(user_id, product_id)
    )""")

    cur.execute("""
    CREATE TABLE chat_sessions (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id       INTEGER REFERENCES users(id),
        session_token TEXT    NOT NULL UNIQUE,
        created_at    TEXT    DEFAULT (datetime('now')),
        updated_at    TEXT    DEFAULT (datetime('now'))
    )""")

    cur.execute("""
    CREATE TABLE chat_messages (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id  INTEGER NOT NULL REFERENCES chat_sessions(id),
        role        TEXT    NOT NULL CHECK(role IN ('user','assistant')),
        content     TEXT    NOT NULL,
        intent_tags TEXT,
        created_at  TEXT    DEFAULT (datetime('now'))
    )""")

    print("[SUCCESS] Da tao xong database.")


def px(photo_id: int) -> str:
    return (
        f"https://images.pexels.com/photos/{photo_id}/"
        f"pexels-photo-{photo_id}.jpeg"
        f"?auto=compress&cs=tinysrgb&w=400&h=400&fit=crop"
    )


def seed_data(cur):
    # ── Seed Users ────────────────────────────────────────────────────────────
    users = [
        ("Nguyen Van A", "guest1@example.com", "0901234567", "male", 2000),
        ("Tran Thi B", "guest2@example.com", "0902345678", "female", 1998),
        ("Le Van C", "guest3@example.com", "0903456789", "male", 1995),
        ("Pham Thi D", "guest4@example.com", "0904567890", "female", 2002),
        ("Hoang Van E", "guest5@example.com", "0905678901", "female", 1997)
    ]
    cur.executemany("""
        INSERT INTO users (name, email, phone, gender, birth_year)
        VALUES (?, ?, ?, ?, ?)
    """, users)
    print("[SUCCESS] Da seed thong tin nguoi dung co ban.")

    # ── Seed 48 Products (6 categories * 8 products) ─────────────────────────
    # Cột: name, slug, category, sub_category, brand, price, sale_price, stock, description, material, color, size_info, origin, warranty, image_url, rating, review_count, sold_count, tags
    products = [
        # ── 1. VÒNG TAY (8 SP) ─────────────────────────────────────────────────
        (
            "Vong tay bac 925 khac ten theo yeu cau", "vong-tay-bac-925-khac-ten",
            "trang suc nu", "vong tay", "Minh Silver", 85000, 75000, 50,
            "Vong tay bac 925 nguyen chat, khac ten hoac thong diep theo yeu cau. Qua tang sinh nhat, ky niem y nghia.",
            "Bac 925", "Bac sang", "Size tu do", "Viet Nam", "6 thang", px(3646113),
            4.8, 124, 89, "bac,khac ten,qua tang,thoi trang,ca nhan hoa"
        ),
        (
            "Vong tay da mat ho tu nhien phong thuy", "vong-tay-mat-ho-tu-nhien",
            "trang suc nu", "vong tay", "Da Quy Viet", 99000, None, 30,
            "Da mat ho tu nhien 100%, hat 8mm. Mang lai may man, tai loc theo phong thuy. Day dan hoi co gian.",
            "Da mat ho tu nhien", "Nau vang", "Chu vi 17-19cm", "Viet Nam", "Khong bao hanh", px(3004561),
            4.6, 89, 45, "phong thuy,da tu nhien,may man,tai loc,nam nu"
        ),
        (
            "Vong tay chi do may man charm ty huu bac", "vong-tay-chi-do-ty-huu-bac",
            "trang suc nu", "vong tay", "Minh Silver", 65000, 55000, 100,
            "Vong tay chi do ben thu cong phoi charm ty huu bac ta mang y nghia may man, tai loc, binh an cho nguoi deo.",
            "Chi lua do, bac 925", "Do phoi bac", "Freesize dieu chinh", "Viet Nam", "1 thang", px(3645648),
            4.9, 210, 150, "chi do,ty huu,binh an,may man,charm bac"
        ),
        (
            "Lac tay charm dau tay de thuong bac ta", "lac-tay-charm-dau-tay",
            "trang suc nu", "vong tay", "Lami", 120000, None, 25,
            "Lac tay bac ta thiet ke soi xich nho manh mai phoi charm dau tay trang men do de thuong, phu hop cho ban gai tre trung.",
            "Bac ta nguyen chat", "Bac, do dau tay", "Chieu dai 15+3cm xich cho", "Viet Nam", "3 thang", px(3646215),
            4.7, 54, 38, "lac tay,charm dau tay,bac ta,de thuong,nu tinh"
        ),
        (
            "Vong tay nam xich kim loai titan ca tinh", "vong-tay-titan-nam-tinh",
            "trang suc nu", "vong tay", "Titan Shop", 75000, None, 40,
            "Vong tay dang xich chat lieu thep titan cao cap, chong gi set tuyet doi. Phong cach hiphop ca tinh cuc ngau cho phai manh.",
            "Thep titan chong gi", "Mau thep mo", "Chieu dai 19cm", "Han Quoc", "Bao hanh tron doi chong gi", px(161385),
            4.5, 96, 68, "titan,vong tay nam,ca tinh,thep khong gi,hiphop"
        ),
        (
            "Vong tay ngoc trai nhan tao sang trong", "vong-tay-ngoc-trai-nhan-tao",
            "trang suc nu", "vong tay", "Queen Pearl", 150000, 135000, 15,
            "Hat ngoc trai nhan tao tron deu bong min, xau chuoi tinh te phoi moc khoa bac y 925. Phu hop phoi do du tiec sang trong.",
            "Ngoc trai nhan tao, khoa bac 925", "Trang ngoc trai", "Chieu dai 17cm", "Viet Nam", "3 thang", px(177303),
            4.8, 42, 23, "ngoc trai,sang trong,du tiec,nu tinh,cao cap"
        ),
        (
            "Vong tay go tram huong tu nhien phong thuy", "vong-tay-tram-huong-tu-nhien",
            "trang suc nu", "vong tay", "Tram Huong Viet", 250000, None, 20,
            "Vong tay che tac tu go tram huong toc kien tu nhien nguyen khoi. Huong thom diu nhe giup thu gian, giam stress.",
            "Go tram huong tu nhien", "Nau moc", "Hat 10mm, 17 hat", "Viet Nam", "Thu tram tron doi", px(4622426),
            4.7, 35, 18, "tram huong,go tu nhien,phong thuy,thu gian,tai loc"
        ),
        (
            "Lac tay co bon la may man dinh da", "lac-tay-co-bon-la-dinh-da",
            "trang suc nu", "vong tay", "Minh Silver", 110000, None, 45,
            "Lac tay bac y phoi charm co 4 la bieu trung cho may man, dinh da Zirconia nhan tao lap lanh phan quang cuc dep.",
            "Bac y 925, da Zirconia", "Bac sang bong", "Moc dieu chinh kich co", "Viet Nam", "6 thang", px(3646195),
            4.8, 88, 59, "co bon la,may man,da lap lanh,bac y,qua sinh nhat"
        ),

        # ── 2. BÔNG TAI (8 SP) ────────────────────────────────────────────────
        (
            "Bong tai bac 925 nu da lap lanh basic", "bong-tai-bac-925-nu-da",
            "trang suc nu", "bong tai", "Minh Silver", 45000, 39000, 150,
            "Khuyen tai dang nu da basic chot van chac chan. Chat lieu bac 925 an toan khong di ung, dinh da pha le nhan tao.",
            "Bac 925, da Cubic Zirconia", "Trang bac sang", "Duong kinh da 4mm", "Viet Nam", "1 thang", px(1453008),
            4.9, 412, 320, "nu da,khuyen tai basic,bac 925,an toan,hang ngay"
        ),
        (
            "Khuyen tai tron titan basic ca tinh", "khuyen-tai-tron-titan",
            "trang suc nu", "bong tai", "Titan Shop", 30000, None, 200,
            "Khuyen tai tron thep titan basic ban det ca tinh cho ca nam va nu. Chot bam khit chac chan khong lo roi rot.",
            "Thep titan", "Bac kim loai, Den", "Duong kinh 10mm, 12mm", "Trung Quoc", "Khong ri set", px(2876326),
            4.7, 189, 120, "khuyen tai tron,titan,ca tinh,nam nu,basic"
        ),
        (
            "Bong tai ngoc trai tu nhien thanh lich", "bong-tai-ngoc-trai-tu-nhien",
            "trang suc nu", "bong tai", "Queen Pearl", 180000, 160000, 35,
            "Doi bong tai nu ngoc trai nuoi nuoc ngot tu nhien 100%. Anh bong xa cu tu nhien cuc dep sang trong lich su.",
            "Ngoc trai nuoc ngot, chan cam bac 925", "Trang nga", "Hat 8mm", "Viet Nam", "6 thang", px(8329649),
            4.8, 76, 52, "ngoc trai tu nhien,thanh lich,nu tinh,cong so,du tiec"
        ),
        (
            "Khuyen tai kep vanh dinh da khong can xo lo", "khuyen-tai-kep-vanh",
            "trang suc nu", "bong tai", "Lami", 55000, None, 80,
            "Kep vanh tai dinh hang da nho lap lanh sang chanh. De mang, co gian nhe om khit van tai ma khong dau tai.",
            "Hop kim xi ma bac, da pha le", "Bac", "Size tu do co gian nhe", "Han Quoc", "Khong bao hanh", px(2876326),
            4.6, 95, 62, "kep vanh tai,khong xo lo,dinh da,Han Quoc,ca tinh"
        ),
        (
            "Bong tai tua rua dang dai phong cach Han", "bong-tai-tua-rua-dang-dai",
            "trang suc nu", "bong tai", "Lami", 65000, None, 50,
            "Bong tai tha dang dai thiet ke soi tua rua manh mai dinh da nho lap lanh bat sang cuc tot khi du tiec hay dao pho.",
            "Hop kim cao cap, da thuy tinh", "Vang anh kim, Bac", "Dai 7.5cm", "Han Quoc", "1 doi 1 trong 77 ngay", px(3645628),
            4.7, 85, 48, "dang dai,tua rua,Han Quoc,dieu da,tiec tung"
        ),
        (
            "Bong tai bac ta hinh co bon la dinh da", "bong-tai-co-bon-la-bac-ta",
            "trang suc nu", "bong tai", "Minh Silver", 95000, None, 60,
            "Bong tai nu hinh co bon la bang bac ta nguyen chat mang lai may man, o giua dinh da Zircon lap lanh tinh xao.",
            "Bac ta, da Zirconia", "Bac sang bong", "Duong kinh 6mm", "Viet Nam", "3 thang", px(3646195),
            4.8, 102, 79, "co bon la,may man,bac ta,da lap lap,de thuong"
        ),
        (
            "Khuyen tai nam xo lo hinh kiem doc la", "khuyen-tai-hinh-kiem-nam",
            "trang suc nu", "bong tai", "Titan Shop", 40000, None, 70,
            "Doi khuyen tai xo lo tha mat hinh thanh kiem co phong cach doc dao, thich hop cho cac ban nam theo duoi gu thoi trang ngau chat.",
            "Thep titan khong gi", "Den ca tinh", "Chieu dai kiem 3cm", "Viet Nam", "Khong bao hanh", px(2876326),
            4.4, 62, 38, "hinh thanh kiem,khuyen tai nam,doc la,titan,phong cach"
        ),
        (
            "Bong tai cuc hoa mi vintage trang men", "bong-tai-cuc-hoa-mi-men",
            "trang suc nu", "bong tai", "Lami", 48000, None, 90,
            "Bong tai nu hinh hoa cuc hoa mi trang men su trang nhuy vang mang phong cach dong que vintage moc mac thanh nha.",
            "Hop kim, men su cao cap", "Trang phoi nhuy vang", "Duong kinh 8mm", "Trung Quoc", "1 doi 1 trong 7 ngay", px(1453008),
            4.6, 73, 50, "cuc hoa mi,vintage,trang men,de thuong,moc mac"
        ),

        # ── 3. DÂY CHUYỀN (8 SP) ──────────────────────────────────────────────
        (
            "Day chuyen bac 925 co bon la may man", "day-chuyen-bac-925-co-bon-la",
            "trang suc nu", "day chuyen", "Minh Silver", 145000, 125000, 50,
            "Day chuyen bac y 925 mat co bon la xanh ngoc bao may man. Mon qua tang lang man y nghia cho ban gai dip sinh nhat.",
            "Bac 925, da cam thach nhan tao", "Day bac, mat xanh ngoc", "Day dai 40+5cm", "Viet Nam", "6 thang", px(3646193),
            4.9, 154, 110, "day chuyen co 4 la,may man,qua tang ban gai,bac 925"
        ),
        (
            "Vong co choker da den phoi charm thanh gia", "vong-co-choker-da-thanh-gia",
            "trang suc nu", "day chuyen", "Titan Shop", 50000, None, 45,
            "Vong co choker chat lieu day da lon mau den om khit co, tha charm hinh thanh gia titan ca tinh co dien.",
            "Day da lon, charm titan", "Den phoi bac", "Chieu rong ban day 1cm, dai tuy chinh", "Viet Nam", "1 thang", px(1453008),
            4.5, 78, 55, "choker da,thanh gia,co dien,ca tinh,nu hoang"
        ),
        (
            "Day chuyen ngoc trai nuoc ngot quy phai", "day-chuyen-ngoc-trai-nuoc-ngot",
            "trang suc nu", "day chuyen", "Queen Pearl", 320000, 290000, 15,
            "Day chuyen ket tu ngoc trai tu nhien nuoc ngot, hat tron deu bong min ruc ro. Phu kien dang cap nang tam ve quy phai.",
            "Ngoc trai nuoc ngot loai A, khoa bac y", "Trang sua anh xa cu", "Chieu dai 45cm", "Viet Nam", "1 nam", px(8329649),
            4.9, 29, 14, "day chuyen ngoc trai,quy phai,sang trong,VIP,qua bieu me"
        ),
        (
            "Day chuyen nam xich titan hiphop ca tinh", "day-chuyen-nam-xich-titan",
            "trang suc nu", "day chuyen", "Titan Shop", 95000, None, 60,
            "Day chuyen nam dang soi xich Cuban titan ca tinh. Soi to ban ham ho mang phong cach thoi trang duong pho hiphop My.",
            "Thep titan sieu ben", "Mau thep trang bong", "Chieu dai xích 55cm, ban rong 6mm", "Han Quoc", "Bao hanh gi set 2 nam", px(161385),
            4.7, 105, 72, "xich Cuban,day chuyen nam,hiphop,titan,sieu ben"
        ),
        (
            "Day chuyen bac dinh da ho ly cau duyen", "day-chuyen-bac-ho-ly",
            "trang suc nu", "day chuyen", "Da Quy Viet", 165000, None, 22,
            "Mat day chuyen bac 925 che tac hinh ho ly chin duoi xao quyet quyen ru om da dao hoa do tu nhien, thu hut tinh duyen may man.",
            "Bac 925, da dao hoa tu nhien", "Bac sang bong, mat da do dao", "Day dai 45cm", "Viet Nam", "3 thang", px(3004561),
            4.8, 48, 30, "da ho ly,cau duyen,tinh duyen,da tu nhien,may man"
        ),
        (
            "Day chuyen mat da thach anh tim tu nhien", "day-chuyen-mat-thach-anh-tim",
            "trang suc nu", "day chuyen", "Da Quy Viet", 135000, None, 30,
            "Mat day chuyen thach anh tim tu nhien duoc mai vat hinh luc lang da sac, bao quang boi day dong cuon xoan moc mac doc la.",
            "Da thach anh tim, day chuyen titan", "Tim, dong co", "Mat da dai 3cm", "Viet Nam", "Khong bao hanh", px(3004561),
            4.6, 39, 21, "thach anh tim,luc lang,dong co,da tu nhien,thien dinh"
        ),
        (
            "Day chuyen doi tinh yeu khoa va chia", "day-chuyen-doi-tinh-yeu",
            "trang suc nu", "day chuyen", "Minh Silver", 199000, None, 40,
            "Set 2 day chuyen doi cho nam and nu. Mat nam hinh o khoa tron co dien, mat nu hinh chia khoa gan da tinh xao khop nhau hoan toan.",
            "Bac 925, dinh da Zircon", "Bac sang", "Day nam 50cm, day nu 42+3cm", "Viet Nam", "6 thang", px(3646113),
            4.8, 65, 42, "day chuyen doi,tinh yeu,chia khoa o khoa,qua valentine,bac"
        ),
        (
            "Day chuyen phi hanh gia vu tru de thuong", "day-chuyen-phi-hanh-gia",
            "trang suc nu", "day chuyen", "Lami", 75000, None, 80,
            "Day chuyen day xich manh mai, mat hinh phi hanh gia nho xinh xan dang om ngoi sao thach anh phat sang trong dem cuc thu vi.",
            "Hop kim cao cap, hat nhua phat quang", "Bac phoi xanh lam", "Chieu dai 45cm", "Trung Quốc", "Khong bao hanh", px(1453008),
            4.6, 92, 60, "phi hanh gia,vu tru,de thuong,phat quang,hoc sinh"
        ),

        # ── 4. NHẪN (8 SP) ────────────────────────────────────────────────────
        (
            "Nhan bac 925 tron basic dieu chinh size", "nhan-bac-925-tron-basic",
            "trang suc nu", "nhan", "Minh Silver", 60000, 50000, 120,
            "Kieu nhan bac tron toi gian phong cach unisex nam nu deo hop. Thiet ke ho ngon de dang bop hay noi rong vua ngon tay.",
            "Bac 925 nguyen chat", "Bac sang", "Freesize ho ngon", "Viet Nam", "3 thang", px(3646113),
            4.8, 305, 230, "nhan tron,toi gian,unisex,bac 925,noi size"
        ),
        (
            "Nhan bac dinh da CZ vuong mien lap lanh", "nhan-vuong-mien-dinh-da",
            "trang suc nu", "nhan", "Minh Silver", 120000, None, 45,
            "Thiet ke nhan hinh vuong mien cong chua long lay, dinh hang chuc vien da CZ lap lanh nhu kim cuong thật ton len su quy phai.",
            "Bac y 925, da CZ cao cap", "Bac sang loang", "Size 5, 6, 7 (ni tay chau A)", "Viet Nam", "6 thang", px(3646195),
            4.7, 94, 68, "nhan vuong mien,công chúa,đá CZ lấp lánh,bạc ý,dự tiệc"
        ),
        (
            "Nhan titan xich xoay ca tinh nam nu", "nhan-titan-xich-xoay",
            "trang suc nu", "nhan", "Titan Shop", 45000, None, 150,
            "Nhan thep titan ban to 8mm o giua tich hop dai xich co kha nang xoay tron linh hoat 360 độ xả stress tiêu khiển rất thú vị.",
            "Thep titan", "Mau thep mo, Den", "Ban rong 8mm, Size 7-10", "Han Quoc", "Bao hanh khong ri set tron doi", px(161385),
            4.6, 210, 140, "nhan xoay,titan xich,xa stress,ca tinh,unisex"
        ),
        (
            "Nhan doi bac dinh da khac ten tinh yeu", "nhan-doi-bac-khac-ten",
            "trang suc nu", "nhan", "Minh Silver", 220000, None, 30,
            "Cap nhan doi bac dinh da Zircon nho cao lang man. Shop ho tro khac ten hoac ngay ky niem mien phi o mat trong long nhan.",
            "Bac ta, da Zirconia", "Bac sang bong", "Ho ngon tu chinh size", "Viet Nam", "6 thang", px(3646215),
            4.9, 87, 54, "nhan doi,cap doi,khac ten mien phi,qua ky niem,tinh yeu"
        ),
        (
            "Nhan ho mat cuoi retro de thuong", "nhan-ho-mat-cuoi-retro",
            "trang suc nu", "nhan", "Lami", 35000, None, 110,
            "Nhan bac ho ngon hinh mat cuoi cuoi xa stress mang mau sac retro co dien. Phong cach de thuong vui ve moi ngay.",
            "Hop kim xi ma bac co", "Bac xam co", "Freesize", "Trung Quoc", "Khong bao hanh", px(1453008),
            4.7, 102, 75, "nhan mat cuoi,retro co dien,de thuong,vui ve"
        ),
        (
            "Nhan da sapphire nhan tao sang trong", "nhan-da-sapphire-nhan-tao",
            "trang suc nu", "nhan", "Queen Pearl", 175000, None, 25,
            "Nhan kim loai xi vang trang mat dinh vien da Sapphire xanh duong dam lon cat giac da canh quyen quy va huyen bi.",
            "Hop kim cao cap xi vang trang, da Sapphire", "Xanh lam dam nhat, bac", "Size 6, 7", "Viet Nam", "3 thang", px(3646116),
            4.8, 38, 20, "da sapphire,xanh duong,quyen luc,sang trong,VIP"
        ),
        (
            "Nhan ty huu chieu tai phong thuy da ngoc", "nhan-ty-huu-phong-thuy",
            "trang suc nu", "nhan", "Da Quy Viet", 110000, None, 40,
            "Nhan ty huu ngam tien che tac bang bot da ngoc cam thach ep cung chiu luc, dem lai van khi chieu tai chieu loc phat dat.",
            "Da ngoc ep tu nhien", "Xanh ngoc cam thach", "Size 8, 9", "Viet Nam", "Khong bao hanh", px(3004561),
            4.5, 62, 35, "ty huu chieu tai,xanh ngoc cam thach,phong thuy,tai loc"
        ),
        (
            "Nhan bac mat xich ca tinh ban to", "nhan-bac-mat-xich-ban-to",
            "trang suc nu", "nhan", "Minh Silver", 95000, None, 65,
            "Kieu nhan ho ban rong 1.2cm dap noi cac mat xich dan xen tinh xao, the hien net ca tinh phong khoang bui bam sanh dieu.",
            "Bac 925", "Bac den hun co", "Ban to ho ngon chinh size", "Viet Nam", "3 thang", px(3646113),
            4.6, 75, 48, "ban to,nhan mat xich,bui bam,bac hun co,ca tinh"
        ),

        # ── 5. PHỤ KIỆN TÓC (8 SP) ────────────────────────────────────────────
        (
            "Kep toc cang cua kim loai dinh da hong", "kep-toc-cang-cua-dinh-da",
            "phu kien nu", "phu kien toc", "Lami", 45000, 38000, 80,
            "Kep cang cua 5 rang bang kim loai ma vang sang chanh, tao hinh hoa hong dinh nhung hat da pha le ong anh giu toc chat.",
            "Kim loai ma vang, da pha le", "Vang anh kim, do hong", "Dai 11cm ban lon", "Viet Nam", "Khong bao hanh", px(3645628),
            4.8, 142, 98, "kep cang cua,kim loai dinh da,kep toc hoa hong,sang chanh"
        ),
        (
            "Bang do tai meo rua mat vai nhung mem", "bang-do-tai-meo-rua-mat",
            "phu kien nu", "phu kien toc", "Lami", 25000, None, 200,
            "Bang do bom thun tai meo cuc dang yeu chat lieu vai nhung sieu mem mai co gian tot, phu kien dac luc luc rua mat trang diem.",
            "Vai thun nhung co gian", "Hong pastel, Trang", "Chu vi dau co gian 45-60cm", "Trung Quoc", "1 doi 1 trong 7 ngay", px(177304),
            4.9, 510, 390, "bang do tai meo,rua mat dap mat na,vai nhung sieu mem,tien loi"
        ),
        (
            "Set 5 day buoc toc vai lua Scrunchie pastel", "set-5-scrunchie-pastel",
            "phu kien nu", "phu kien toc", "Lami", 30000, None, 180,
            "Tui 5 day buoc toc vai lua nhun beo Scrunchie mau pastel trang nha. Chat lua mem muot khong gay gay rung dut toc khi buoc.",
            "Vai lua satin muot", "Hong, Xanh mint, Kem, Tim, Vang", "Duong kinh nhun beo 8cm", "Viet Nam", "Khong bao hanh", px(1453008),
            4.8, 356, 280, "scrunchie vai lua,pastel,buoc toc nhun beo,khong rung toc"
        ),
        (
            "Kep toc ngoc trai nhan tao Han Quoc", "kep-toc-ngoc-trai-han-quoc",
            "phu kien nu", "phu kien toc", "Queen Pearl", 35000, None, 100,
            "Kep tam dinh doc cac vien ngoc trai tron bong loang cuc trendy Han Quoc, diem xuyet tao diem nhan nhe nhang lich su cho mai toc.",
            "Hat ngoc trai, kep sat ma vang", "Trang ngoc trai phoi vang", "Chieu dai kep 8cm", "Han Quoc", "Khong bao hanh", px(177304),
            4.7, 128, 92, "kep tam ngoc trai,Han Quoc style,dieu da thanh lich"
        ),
        (
            "Tram cai toc co trang can go phoi hoa sen", "tram-cai-toc-co-trang",
            "phu kien nu", "phu kien toc", "Lami", 85000, None, 40,
            "Tram cai toc can bang go mun den tron nhan bong, tren dau tram dinh hoa sen bang ngoc gia ket tua rua chuong keu leng keng co kinh.",
            "Go mun tu nhien, ngoc cam thach ep", "Mun den phoi ngoc trang xanh", "Dai 18cm", "Viet Nam", "1 thang", px(3004561),
            4.6, 52, 28, "tram cai toc,co trang,go mun,tua rua hoa sen,ao dai chup anh"
        ),
        (
            "Bom toc dinh hat da lap lanh sang chanh", "bom-toc-dinh-da-sang-chanh",
            "phu kien nu", "phu kien toc", "Lami", 65000, None, 60,
            "Cai toc bang do ban manh dinh full da kim cuong nhan tao nho lap lanh phat quang, mang lai ve kieu sa dai cac chuan tieu thu.",
            "Khung kim loai deo boc ni, da pha le", "Bac lap lanh", "Freesize om dau em ai", "Viet Nam", "Khong bao hanh", px(3646195),
            4.8, 89, 56, "bom toc dinh da,bang do lap lanh,tieu thu kieu sa,tiec cuoi"
        ),
        (
            "Kep toc mai hinh no voan to bay bong", "kep-toc-no-voan-to",
            "phu kien nu", "phu kien toc", "Lami", 28000, None, 130,
            "Chiec kep toc mai trang tri bang no doi khong lo chat lieu vai voan to bong nhe mong canh buom mem mai thuoc tha nu tinh.",
            "Kep mo vit kim loai, vai voan to", "Kem sua, Den quy toc", "Kich thuoc no 15x18cm", "Trung Quoc", "Khong bao hanh", px(1453008),
            4.7, 105, 80, "kep toc no to,no voan to,bong benh cong chua,ban chay"
        ),
        (
            "Set 10 kep tam den mo basic cho nu", "set-10-kep-tam-den",
            "phu kien nu", "phu kien toc", "Lami", 15000, None, 500,
            "Vi 10 chiec kep tam den son nham dau boc tron tinh te chong xuoc da dau, phu kien basic co dinh cac lon toc con thua gon gang.",
            "Thep lo xo son tinh dien nham", "Den mo", "Chieu dai 5.5cm", "Viet Nam", "Khong bao hanh", px(2876326),
            4.9, 895, 780, "kep tam den,basic kep toc,co dinh toc con,gia re sinh vien"
        ),

        # ── 6. KÍNH MẮT & PHỤ KIỆN THỜI TRANG (8 SP) ─────────────────────────
        (
            "Kinh mat gong vuong chong tia UV nam nu", "kinh-mat-gong-vuong-uv",
            "phu kien nu", "kinh mat", "Vina Glass", 135000, 115000, 60,
            "Kinh ram gong vuong den bong thoi thuong unisex. Trong kinh phan cuc Polaroid chuan chong tia UV400 bao ve mat tuyet doi duoi nang.",
            "Gong nhua Acetate deo dai, ban le kim loai", "Den bong, Trong ram toi", "Size 52-20-145", "Viet Nam", "6 thang", px(3645672),
            4.8, 168, 120, "kinh mat gong vuong,UV400 bao ve mat,Polaroid phan cuc,unisex"
        ),
        (
            "Kinh mat mat meo phong cach Retro Han", "kinh-mat-mat-meo-retro",
            "phu kien nu", "kinh mat", "Vina Glass", 95000, None, 55,
            "Kinh mat nu dang mat meo xech kieu sa ca tinh, chat gong nhua deo om mat thoai mai phong cach chup anh dao pho cuc sang chanh.",
            "Gong nhua PC deo, Trong acrylic UV400", "Den, Trang sua, Doi moi", "Size 50-18-142", "Han Quoc", "3 thang", px(177304),
            4.7, 98, 65, "mat meo xech,kinh ram nu,chup hinh dao pho,retro Han Quoc"
        ),
        (
            "Kinh tron Nobita gong kim loai gia can", "kinh-tron-nobita-gia-can",
            "phu kien nu", "kinh mat", "Vina Glass", 75000, None, 90,
            "Kinh gia can gong kim loai manh mai hinh tron Nobita ngo tau de thuong. Trong mat 0 do chong anh sang xanh co the thay trong can.",
            "Gong hop kim deo manh, chong gi", "Bac, Vang, Den mảnh", "Duong kinh trong 48mm", "Viet Nam", "3 thang", px(2876326),
            4.6, 112, 85, "kinh Nobita tron,giac an 0 do,chong anh sang xanh,thay trong duoc"
        ),
        (
            "That lung nam khoa kim loai titan da PU", "that-lung-nam-da-pu",
            "phu kien nu", "kinh mat", "Vina Glass", 120000, None, 70,
            "Day nit nam ban rong 3.5cm bang da PU cao cap 2 lop mem dai ben bi, dau khoa kim chat lieu hop kim titan duc nguyen khoi chong gi.",
            "Da PU cao cap, mat khoa titan", "Day den, Khoa bac mo", "Chieu dai 120cm ban rong 3.5cm", "Viet Nam", "3 thang", px(3645672),
            4.6, 88, 59, "that lung nam,da PU sieu ben,khoa kim titan,lich su cong so"
        ),
        (
            "Day lung nu ban nho that vay dam lich su", "day-lung-nu-ban-nho",
            "phu kien nu", "kinh mat", "Lami", 50000, None, 120,
            "That lung nu ban sieu manh 1.2cm, khoa truot tron kim loai dinh hat trai tinh xao. Diem nhan hoan hao ton vong eo thon gon khi mac vay.",
            "Da tong hop, mat hop kim dinh ngoc trai", "Den, Nau bo, Trang sua", "Ban rong 1.2cm dai 100cm", "Viet Nam", "Khong bao hanh", px(1453008),
            4.8, 67, 44, "day lung vay dam,ban nho thanh lich,khoa ngoc trai truot"
        ),
        (
            "Kinh mat the thao gong om mat chong bui", "kinh-mat-the-thao-om-mat",
            "phu kien nu", "kinh mat", "Vina Glass", 110000, None, 40,
            "Kinh mat thiet ke khi dong hoc gong nhua deo cong om sat mat, trong trang guong doi mau chong bui can gio ly tuong di xe may chay bo.",
            "Gong nhua deo chiu luc, Trong guong doi mau", "Gong den, Trong guong doi mau bay sac", "Freesize om sat thai duong", "Viet Nam", "1 thang", px(3645672),
            4.5, 54, 32, "kinh the thao di phuot,trong trang guong,chong bui can gio"
        ),
        (
            "Kinh mat gong kim loai phi cong co dien", "kinh-mat-phi-cong-co-dien",
            "phu kien nu", "kinh mat", "Vina Glass", 150000, None, 30,
            "Kinh ram phi cong (Aviator) huyen thoai sang trong. Khung kim loai xi ma vang cuc manh bong bay, trong mat rau muong xanh reu co dien.",
            "Khung hop kim sieu nhe ma dien, Trong thuy tinh cuong luc", "Khung vang, Kinh ram xanh reu", "Size 58-14-135", "Trung Quoc", "3 thang", px(177304),
            4.8, 45, 25, "kinh ram phi cong,Aviator co dien,gong ma vang,trong thuy tinh"
        ),
        (
            "Hop dung kinh mat boc da kem khan lau", "hop-dung-kinh-boc-da",
            "phu kien nu", "kinh mat", "Vina Glass", 35000, None, 150,
            "Hop dung kinh phom cung nap day hit nam cham thong minh boc da PU van go sang trong. Long lot ni min chong xuoc kem khan lau mem.",
            "Khung sat chiu luc, boc da PU, lot ni", "Nau van go, Den nham", "Dai 16cm rong 6cm cao 4cm", "Viet Nam", "Khong bao hanh", px(161385),
            4.9, 120, 95, "hop dung kinh mat,boc da van go,lot ni chong xuoc,phu kien kinh"
        )
    ]

    cur.executemany("""
        INSERT INTO products (
            name, slug, category, sub_category, brand, price, sale_price, stock,
            description, material, color, size_info, origin, warranty, image_url,
            rating, review_count, sold_count, tags, is_active
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
    """, products)
    print("[SUCCESS] Da seed xong 48 san pham.")


def build_chroma_index():
    print("[CHROMA] Ket noi ChromaDB...")

    # Xóa thư mục Chroma store cũ nếu có để tránh conflict
    if os.path.exists(CHROMA_PATH):
        try:
            shutil.rmtree(CHROMA_PATH)
            print("[CHROMA] Lam sach ChromaDB cu.")
        except Exception as e:
            print("[CHROMA] Khong the xoa ChromaDB cu.")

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

    # Đọc sản phẩm từ SQLite
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM products WHERE is_active = 1").fetchall()
    conn.close()

    if not rows:
        print("[CHROMA] Khong co san pham de index.")
        return

    docs, ids, metas = [], [], []
    for r in rows:
        p = dict(r)

        # Build text biểu diễn sản phẩm phục vụ search ngữ nghĩa
        sale = f" (giá sale: {int(p['sale_price']):,}đ)" if p.get("sale_price") else ""
        doc_text = (
            f"Tên sản phẩm: {p['name']}\n"
            f"Danh mục: {p['category']} > {p.get('sub_category','')}\n"
            f"Thương hiệu: {p.get('brand','')}\n"
            f"Giá: {int(p['price']):,}đ{sale}\n"
            f"Chất liệu: {p.get('material','')}\n"
            f"Màu sắc: {p.get('color','')}\n"
            f"Đặc điểm: {p.get('description','')}\n"
            f"Đặc tính nổi bật: {p.get('tags','')}"
        )

        docs.append(doc_text)
        ids.append(str(p["id"]))
        metas.append({
            "id":           p["id"],
            "name":         p["name"],
            "slug":         p["slug"],
            "category":     p["category"],
            "sub_category": p.get("sub_category") or "",
            "price":        float(p["price"]),
            "sale_price":   float(p["sale_price"]) if p.get("sale_price") else 0.0,
            "stock":        int(p["stock"]),
            "rating":       float(p.get("rating") or 0),
            "review_count": int(p.get("review_count") or 0),
            "sold_count":   int(p.get("sold_count") or 0),
            "image_url":    p.get("image_url") or "",
            "tags":         p.get("tags") or ""
        })

    collection.upsert(documents=docs, ids=ids, metadatas=metas)
    print("[CHROMA] Da dong bo vao ChromaDB.")


def main():
    print("[START] Khoi tao database...")
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    create_tables(cur)
    seed_data(cur)
    conn.commit()
    conn.close()
    print("[SUCCESS] SQLite khoi tao thanh cong.")

    build_chroma_index()
    print("[SUCCESS] Hoan tat tat ca cong doan!")

if __name__ == "__main__":
    main()
