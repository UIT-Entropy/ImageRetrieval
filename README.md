# ChickenGuy — ImageRetrieval

Đồ án Truy xuất thông tin, lớp DS314.R11. Tìm frame trong 5.000 ảnh Castle5000 bằng ảnh, caption hoặc Hybrid.

| Thành viên | MSSV |
| --- | --- |
| Nguyễn Bảo Quân | 24521436 |
| Bùi Thị Thanh Tuyền | 24521956 |
| Phạm Nguyễn Minh Hiền | 24520478 |
| Bùi Đức Gia Huy | 24520650 |

## Cài đặt và dựng chỉ mục

Windows PowerShell, Git, Python 3.11 và Node.js 22.12 trở lên.

    git clone https://github.com/UIT-Entropy/ImageRetrieval.git
    cd ImageRetrieval
    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r source/image_retrieval/requirements-api.txt
    npm --prefix frontend ci
    npm --prefix frontend run build
    .\.venv\Scripts\python.exe source/image_retrieval/download_data.py
    Copy-Item .env.example .env

    $out = 'source/image_retrieval/output'
    $release = 'https://github.com/UIT-Entropy/ImageRetrieval/releases/download/data-v1'
    curl.exe -fL "$release/multi-embeddings.zip" -o "$out/multi-embeddings.zip"
    Expand-Archive "$out/multi-embeddings.zip" -DestinationPath $out
    .\.venv\Scripts\python.exe source/image_retrieval/build_index.py --artifacts "$out/image_retrieval_output" --embeddings "$out/multi-embeddings/embeddings" --output "$out/multi-index"

    curl.exe -fL "$release/caption-qwen4b.zip" -o "$out/caption-qwen4b.zip"
    Expand-Archive "$out/caption-qwen4b.zip" -DestinationPath $out
    .\.venv\Scripts\python.exe source/image_retrieval/caption_index.py "$out/captions_castle5000.json" "$out/caption-kaggle-qwen4b"

Dữ liệu và vector có sẵn tại [Release data-v1](https://github.com/UIT-Entropy/ImageRetrieval/releases/tag/data-v1).

## Chạy bằng GPU Kaggle

Điền KAGGLE_USERNAME và KAGGLE_API_TOKEN vào .env bằng tài khoản Kaggle có GPU và Internet.

    foreach ($slot in 1..2) {
        .\.venv\Scripts\python.exe source/image_retrieval/manage_workers.py push --workers 2 --slot $slot
        if ($LASTEXITCODE) { throw "Kaggle push failed for slot $slot" }
    }
    foreach ($slot in 1..2) {
        .\.venv\Scripts\python.exe source/image_retrieval/manage_workers.py connect --workers 2 --slot $slot
        if ($LASTEXITCODE) { throw "Kaggle connection failed for slot $slot" }
    }
    .\.venv\Scripts\python.exe -m source.image_retrieval --profile multi

Mở [demo](http://127.0.0.1:8100/images) → **Luyện tập** → **Ctrl+S** → **Hybrid**. Thử “Người áo xanh đang rửa chén ở bồn rửa”. Kết quả hiển thị ảnh, ID và điểm xếp hạng.

## Đánh giá

Giữ hai worker hoạt động rồi mở PowerShell thứ hai tại thư mục repo.

    .\.venv\Scripts\python.exe -X utf8 evaluation/retrieval.py --run

[Tập truy vấn và nhãn liên quan](evaluation/queries.json) · [Kết quả đã lưu](evaluation/results) · [Kiến trúc hệ thống](docs/system_architecture.pdf)
