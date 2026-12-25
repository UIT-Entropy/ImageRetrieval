# ChickenGuy — ImageRetrieval

Đồ án Truy xuất thông tin, lớp DS314.R11. Hệ thống tìm frame trong 5.000 ảnh Castle5000 bằng vector ảnh, caption hoặc Hybrid. Giao diện hỗ trợ lọc đối tượng, tìm theo chuỗi sự kiện và nộp qua DRES.

| Thành viên | MSSV |
| --- | --- |
| Nguyễn Bảo Quân | 24521436 |
| Bùi Thị Thanh Tuyền | 24521956 |
| Phạm Nguyễn Minh Hiền | 24520478 |
| Bùi Đức Gia Huy | 24520650 |

## 1. Cài đặt và tải dữ liệu

Cần Git, Python 3.11 và Node.js 22.12 trở lên. Chạy trong PowerShell.

    git clone https://github.com/UIT-Entropy/ImageRetrieval.git
    cd ImageRetrieval
    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r source/image_retrieval/requirements-api.txt
    npm --prefix frontend ci
    npm --prefix frontend run build
    .\.venv\Scripts\python.exe source/image_retrieval/download_data.py
    Copy-Item .env.example .env

Ảnh, metadata và các gói vector có sẵn ở [GitHub Release data-v1](https://github.com/UIT-Entropy/ImageRetrieval/releases/tag/data-v1).

## 2. Dựng chỉ mục

Chạy một lần trong thư mục repo.

    $out = 'source/image_retrieval/output'
    $release = 'https://github.com/UIT-Entropy/ImageRetrieval/releases/download/data-v1'
    curl.exe -fL "$release/multi-embeddings.zip" -o "$out/multi-embeddings.zip"
    Expand-Archive "$out/multi-embeddings.zip" -DestinationPath $out
    .\.venv\Scripts\python.exe source/image_retrieval/build_index.py --artifacts "$out/image_retrieval_output" --embeddings "$out/multi-embeddings/embeddings" --output "$out/multi-index"

    curl.exe -fL "$release/caption-qwen4b.zip" -o "$out/caption-qwen4b.zip"
    Expand-Archive "$out/caption-qwen4b.zip" -DestinationPath $out
    .\.venv\Scripts\python.exe source/image_retrieval/caption_index.py "$out/captions_castle5000.json" "$out/caption-kaggle-qwen4b"
## 3. Chạy với hai GPU worker Kaggle

Điền KAGGLE_USERNAME và KAGGLE_API_TOKEN vào .env. Tài khoản cần quyền chạy notebook có GPU và Internet. Giữ IMAGE_GPU_WORKERS=2. Nếu dùng tài khoản phụ cho worker thứ hai, điền thêm KAGGLE_USERNAME_2 và KAGGLE_API_TOKEN_2. Giữ token trong .env trên máy.

Hai worker Kaggle xử lý suy luận cho caption và ảnh. Các lệnh sau khởi động worker, kết nối rồi mở API phục vụ giao diện.

    foreach ($slot in 1..2) {
        .\.venv\Scripts\python.exe source/image_retrieval/manage_workers.py push --workers 2 --slot $slot
        if ($LASTEXITCODE) { throw "Kaggle push failed for slot $slot" }
    }
    foreach ($slot in 1..2) {
        .\.venv\Scripts\python.exe source/image_retrieval/manage_workers.py connect --workers 2 --slot $slot
        if ($LASTEXITCODE) { throw "Kaggle connection failed for slot $slot" }
    }
    .\.venv\Scripts\python.exe -m source.image_retrieval --profile multi

Mở [web demo](http://127.0.0.1:8100/images), chọn **Luyện tập**, bấm **Ctrl+S**, chọn **Qwen 2B** hoặc **Hybrid**, rồi thử “Một người đàn ông áo xanh đang rửa chén ở bồn rửa”. Kết quả là bảng frame xếp hạng có ảnh thu nhỏ, ID và điểm. Chạy vài truy vấn để warm up trước khi đo thời gian.

Agent là tùy chọn. Sau khi cài và đăng nhập CLI, đặt QUERY_AGENT_PROVIDER thành codex hoặc claude trong .env, chọn model qua CODEX_QUERY_MODEL hoặc CLAUDE_QUERY_MODEL, khởi động lại backend rồi bấm **Ctrl+G**.

## 4. Chạy đánh giá

Chạy các lệnh dưới đây từ thư mục repo. Lệnh đầu đọc kết quả đã lưu. Hai lệnh có --run cần backend profile multi và cả hai worker Kaggle đang hoạt động.

    .\.venv\Scripts\python.exe -X utf8 evaluation/retrieval.py
    .\.venv\Scripts\python.exe -X utf8 evaluation/retrieval.py --run
    .\.venv\Scripts\python.exe -X utf8 evaluation/search_time.py --run

[Tập truy vấn và nhãn liên quan](evaluation/queries.json) · [Kết quả đã lưu](evaluation/results) · [Kiến trúc hệ thống](docs/system_architecture.pdf)
