# ChickenGuy — ImageRetrieval

Đồ án Truy xuất thông tin, lớp DS314.R11. Hệ thống tìm frame trong 5.000 ảnh Castle5000 bằng vector ảnh, caption hoặc Hybrid. Giao diện hỗ trợ lọc đối tượng, tìm theo chuỗi sự kiện và nộp qua DRES.

| Thành viên | MSSV |
| --- | --- |
| Nguyễn Bảo Quân | 24521436 |
| Bùi Thị Thanh Tuyền | 24521956 |
| Phạm Nguyễn Minh Hiền | 24520478 |
| Bùi Đức Gia Huy | 24520650 |

## 1. Mở demo trên Windows

Cần Git, Python 3.11 và Node.js 22.12 trở lên. Chạy trong PowerShell.

    git clone https://github.com/UIT-Entropy/ImageRetrieval.git
    cd ImageRetrieval
    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r source/image_retrieval/requirements-api.txt
    npm --prefix frontend ci
    npm --prefix frontend run build
    .\.venv\Scripts\python.exe source/image_retrieval/download_data.py
    .\.venv\Scripts\python.exe source/image_retrieval/search_api.py

Script tải ảnh và metadata từ [GitHub Release data-v1](https://github.com/UIT-Entropy/ImageRetrieval/releases/tag/data-v1). Mở [web demo](http://127.0.0.1:8100/images), chọn **Luyện tập**. Chế độ cơ bản hỗ trợ duyệt ảnh, lọc metadata và tìm bằng ảnh tham chiếu với vector có sẵn.

Ví dụ, đặt giờ từ 19 đến 19 rồi bấm **Tìm ảnh** để xem frame và ID trong khung giờ đó. Mở một frame bằng ID **day1_Kitchen_19_3449** để xem ảnh và các frame lân cận.

## 2. Bật tìm theo mô tả bằng GPU

Dừng server demo bằng Ctrl+C. Tải vector có sẵn và dựng chỉ mục ảnh một lần.

    Copy-Item .env.example .env
    $out = 'source/image_retrieval/output'
    $release = 'https://github.com/UIT-Entropy/ImageRetrieval/releases/download/data-v1'
    curl.exe -fL "$release/multi-embeddings.zip" -o "$out/multi-embeddings.zip"
    Expand-Archive "$out/multi-embeddings.zip" -DestinationPath $out
    .\.venv\Scripts\python.exe source/image_retrieval/build_index.py --artifacts "$out/image_retrieval_output" --embeddings "$out/multi-embeddings/embeddings" --output "$out/multi-index"

**GPU laptop NVIDIA.** Ví dụ dưới đây dùng PyTorch CUDA 12.8 và cần driver tương thích.

    .\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python.exe -m pip install -r source/image_retrieval/requirements-gpu.txt
    .\.venv\Scripts\python.exe -m source.image_retrieval --profile local

**GPU Kaggle cho Caption, Hybrid và Temporal.** Điền KAGGLE_USERNAME và KAGGLE_API_TOKEN của người chạy vào .env. Tài khoản cần GPU và Internet. Giữ IMAGE_GPU_WORKERS=2. Nếu chia qua tài khoản thứ hai, điền thêm KAGGLE_USERNAME_2 và KAGGLE_API_TOKEN_2. Chỉ lưu token trong .env local.

    curl.exe -fL "$release/caption-qwen4b.zip" -o "$out/caption-qwen4b.zip"
    Expand-Archive "$out/caption-qwen4b.zip" -DestinationPath $out
    .\.venv\Scripts\python.exe source/image_retrieval/caption_index.py "$out/captions_castle5000.json" "$out/caption-kaggle-qwen4b"
    foreach ($slot in 1..2) {
        .\.venv\Scripts\python.exe source/image_retrieval/manage_workers.py push --workers 2 --slot $slot
        if ($LASTEXITCODE) { throw "Kaggle push failed for slot $slot" }
    }
    foreach ($slot in 1..2) {
        .\.venv\Scripts\python.exe source/image_retrieval/manage_workers.py connect --workers 2 --slot $slot
        if ($LASTEXITCODE) { throw "Kaggle connection failed for slot $slot" }
    }
    .\.venv\Scripts\python.exe -m source.image_retrieval --profile multi

Mở web, bấm **Ctrl+S**, chọn **Qwen 2B** hoặc **Hybrid**, rồi thử “Một người đàn ông áo xanh đang rửa chén ở bồn rửa”. Kết quả là bảng frame xếp hạng có ảnh thu nhỏ, ID và điểm. Chạy vài truy vấn để warm up trước khi đo thời gian.

Agent là tùy chọn. Sau khi cài và đăng nhập CLI, đặt QUERY_AGENT_PROVIDER thành codex hoặc claude trong .env, chọn model qua CODEX_QUERY_MODEL hoặc CLAUDE_QUERY_MODEL, khởi động lại backend rồi bấm **Ctrl+G**.

## 3. Chạy đánh giá

Chạy các lệnh dưới đây từ thư mục repo. Lệnh đầu đọc kết quả đã lưu. Hai lệnh có --run cần backend profile multi và cả hai worker Kaggle đang hoạt động.

    .\.venv\Scripts\python.exe -X utf8 evaluation/retrieval.py
    .\.venv\Scripts\python.exe -X utf8 evaluation/retrieval.py --run
    .\.venv\Scripts\python.exe -X utf8 evaluation/search_time.py --run

[Tập truy vấn và nhãn liên quan](evaluation/queries.json) · [Kết quả đã lưu](evaluation/results) · [Kiến trúc hệ thống](docs/system_architecture.pdf)
