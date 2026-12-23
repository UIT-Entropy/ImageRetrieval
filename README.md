# ImageRetrieval

Tìm frame trong 5.000 ảnh Castle5000 bằng ảnh, caption hoặc Hybrid. API, dữ liệu và web chạy trên máy của bạn. Chọn GPU laptop hoặc GPU Kaggle cho phần chạy model.

Đồ án cuối kỳ môn Rút trích và truy vấn thông tin (DS314.R11), nhóm **ChickenGuy**. GVHD: TS. Nguyễn Văn Kiệt, TS. Trần Quang Linh.

Thành viên: Nguyễn Bảo Quân, Bùi Thị Thanh Tuyền, Phạm Nguyễn Minh Hiền, Bùi Đức Gia Huy.

Đầu vào là mô tả tiếng Việt (có thể kèm ảnh và bộ lọc), đầu ra là danh sách frame xếp hạng theo độ phù hợp. Xem [ví dụ](#ví-dụ-đầu-vào-và-đầu-ra) và [cách tái lập số liệu](#5-đánh-giá-và-tái-lập-số-liệu).

## 1. Cài đặt trên Windows

Cần Git, Python 3.11–3.12 và Node.js 22.12+. Chạy PowerShell tại thư mục repo. Bộ ảnh tải khoảng 1,5 GB, các gói vector khoảng 175 MB. Chừa thêm dung lượng cho file giải nén, index và model.

```powershell
git clone https://github.com/UIT-Entropy/ImageRetrieval.git
cd ImageRetrieval
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r source/image_retrieval/requirements-api.txt
Copy-Item .env.example .env
npm --prefix frontend ci
npm --prefix frontend run build
python source/image_retrieval/download_data.py
```

Tải vector đã tính sẵn và dựng Qdrant local. Chạy một lần trên mỗi máy.

```powershell
$out = 'source/image_retrieval/output'
$release = 'https://github.com/UIT-Entropy/ImageRetrieval/releases/download/data-v1'

curl.exe -fL "$release/multi-embeddings.zip" -o "$out/multi-embeddings.zip"
if ($LASTEXITCODE) { throw 'Tải vector ảnh thất bại' }
Expand-Archive "$out/multi-embeddings.zip" -DestinationPath $out -Force
python source/image_retrieval/build_index.py --artifacts "$out/image_retrieval_output" --embeddings "$out/multi-embeddings/embeddings" --output "$out/multi-index"
```

Trong `.env` đặt `IMAGE_MULTI_INDEX=source/image_retrieval/output/multi-index`. Nếu muốn dùng **Caption hoặc Hybrid**, dựng thêm index caption ở mục 3.

## 2. Chạy bằng GPU laptop

Dùng NVIDIA GPU và driver hỗ trợ CUDA phù hợp. Ví dụ dưới đây dùng CUDA 12.8. Qwen VL 2B chạy NF4 4-bit, cùng SigLIP2, EVA-CLIP và DFN-CLIP.

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r source/image_retrieval/requirements-gpu.txt
python -m source.image_retrieval --profile local --smoke
python -m source.image_retrieval --profile local
```

Nếu thiếu VRAM, đặt `IMAGE_LOCAL_MODEL_CACHE=1` rồi khởi động lại. Encoder caption 4B dùng worker Kaggle ở mục 3.

## 3. Chạy bằng GPU Kaggle

Mỗi bạn bật GPU và Internet trên Kaggle, tạo API token rồi điền `KAGGLE_USERNAME` và `KAGGLE_API_TOKEN` trong `.env`. Toàn bộ worker dùng cùng tài khoản mặc định. Có thể điền thêm `KAGGLE_USERNAME_2` và `KAGGLE_API_TOKEN_2` hoặc cặp biến đuôi `_3` để chia tài khoản. Giữ `.env` riêng trên máy.

| Số worker | Slot 1 | Slot 2 | Slot 3 |
| --- | --- | --- | --- |
| 2 | Qwen Embedding 4B cho caption | Qwen VL 2B, reranker và model nhỏ | |
| 3 | Qwen Embedding 4B cho caption | Qwen VL 2B và reranker | SigLIP2, EVA, DFN |

Dựng index caption một lần với vector tải sẵn.

```powershell
$out = 'source/image_retrieval/output'
curl.exe -fL 'https://github.com/UIT-Entropy/ImageRetrieval/releases/download/data-v1/caption-qwen4b.zip' -o "$out/caption-qwen4b.zip"
if ($LASTEXITCODE) { throw 'Tải vector caption thất bại' }
Expand-Archive "$out/caption-qwen4b.zip" -DestinationPath $out -Force
python source/image_retrieval/caption_index.py "$out/captions_castle5000.json" "$out/caption-kaggle-qwen4b"
```

Đặt `IMAGE_GPU_WORKERS=2` hoặc `3` trong `.env` và dùng cùng số đó ở lệnh sau. `push` gửi notebook private. `connect` chờ GPU, kiểm tra model rồi ghi kết nối local.

```powershell
$workerCount = 2
foreach ($slot in 1..$workerCount) {
    python source/image_retrieval/manage_workers.py push --workers $workerCount --slot $slot
    if ($LASTEXITCODE) { throw "Push slot $slot thất bại" }
}
foreach ($slot in 1..$workerCount) {
    python source/image_retrieval/manage_workers.py connect --workers $workerCount --slot $slot
    if ($LASTEXITCODE) { throw "Kết nối slot $slot thất bại" }
}
python -m source.image_retrieval --profile multi
```

Khi tunnel hết hạn, chạy lại `push` và `connect` cho slot đó. Sau khi mở web hoặc nối lại worker, tìm thử vài lượt với mỗi model định dùng để warm up.

## 4. Dùng web

Mở [ImageRetrieval](http://127.0.0.1:8100/images). Chọn **Luyện tập** hoặc đăng nhập **DRES**, chọn Evaluation nếu có nhiều phiên. **Nộp QA** gửi câu trả lời chữ. Nút gửi trên ảnh nộp frame.

- **Ctrl+S** mở tìm kiếm. Chọn **Hybrid · Caption + Ảnh** và Top 20 để bắt đầu. Với câu nhiều người, nhập dấu hiệu riêng nhất làm query rồi thêm mỗi người một hint.
- **Lịch sử → Tạo phiên** để đặt tên câu. Mỗi phiên lưu 20 lượt gần nhất cùng các trang BXH đã xem trên trình duyệt này. Mở lại BXH giữ nguyên thứ hạng và điểm. Lượt dùng ảnh upload bỏ qua lịch sử.
- Ô **ID ảnh** phía trên lưới mở thẳng một ảnh bằng ID đầy đủ (`day1_Kitchen_12_320`) hoặc dạng ngắn giờ_frame (`12_320`), không đổi truy vấn đang có.
- Trong ảnh phóng to, **←/→** (hoặc **A/D**) chuyển theo bảng xếp hạng và **Shift + ←/→** xem frame liền kề. **Tìm tương tự** giữ nguyên ô truy vấn; nút **Quay lại kết quả trước** đưa về bảng xếp hạng cũ. **Preview** ẩn bảng chi tiết.

### Agent tùy chọn

```powershell
npm install -g @openai/codex
codex login
codex login status
```

Chọn provider và model trong .env rồi khởi động lại API. Nhấn **Ctrl+G** để mở agent.

| Provider | Cấu hình | Đăng nhập |
| --- | --- | --- |
| Codex CLI (mặc định) | QUERY_AGENT_PROVIDER=codex, CODEX_QUERY_MODEL=gpt-6-luna | codex login |
| Claude Code | QUERY_AGENT_PROVIDER=claude, CLAUDE_QUERY_MODEL=haiku hoặc sonnet, opus, model ID | claude auth login |

Cài [Claude Code](https://code.claude.com/docs/en/setup) nếu chọn Claude. Dùng model mà tài khoản của bạn có quyền truy cập. Nếu executable ngoài PATH, đặt CODEX_QUERY_EXECUTABLE hoặc CLAUDE_QUERY_EXECUTABLE theo provider.

| Cú pháp | Bộ lọc |
| --- | --- |
| `2 người` hoặc `đúng 2 người` | Đúng hai người |
| `ít nhất 2 người`, `tối đa 3 người` | Từ hai người hoặc tối đa ba người |
| `hơn 2 người`, `dưới 3 người` | So sánh nghiêm ngặt, lần lượt từ ba người và tối đa hai người |
| `thêm áo đỏ`, `2 chai xanh dương` | Màu gắn với chính object được đếm |
| `không có chai` | Số chai phát hiện bằng 0 |
| `ngày 1`, `day1` | Lọc ngày nếu ngày đó có trong dữ liệu |
| `lúc 9h`, `từ 8h đến 10h`, `8h-10h` | Lọc theo giờ, gồm cả hai đầu mốc |
| `bỏ màu`, `bỏ giờ`, `bỏ ngày` | Xóa nhóm điều kiện tương ứng |

Ví dụ có thể copy: **đúng 2 người, thêm áo đỏ, ngày 1, từ 8h đến 10h**.
Bộ lọc nhanh dùng số đếm detection và giữ các điều kiện hiện tại ngoài phần vừa sửa.
Có thể dùng tên nhãn tiếng Anh trong bộ lọc hoặc alias tiếng Việt. Màu xanh
nên ghi rõ **xanh lá** hoặc **xanh dương**. Các câu mô tả hành động, câu có điều kiện
ngoài cú pháp hoặc cần số đếm metadata gốc được chuyển sang provider đã chọn để lập kế hoạch tìm ảnh.

## 5. Đánh giá và tái lập số liệu

Các script nằm trong `evaluation/`. Mặc định chúng đọc kết quả đã lưu nên chạy được ngay sau khi cài `requirements-api.txt`.

| Lệnh | Số liệu trong báo cáo | Cần thêm |
| --- | --- | --- |
| `python evaluation/retrieval.py` | R@K, P@5, MRR, MAP, nDCG@20 của các chế độ; số câu trong top 20 theo mức hint | — |
| `python evaluation/dataset_stats.py` | Thống kê dữ liệu và caption | index, caption, vector SigLIP 2 (mục 1 và 3) |
| `python evaluation/model_time.py` | Thời gian chạy từng model | — |
| `python evaluation/search_time.py` | Thời gian từ lúc gửi truy vấn đến khi nhận đủ 20 ảnh | — |
| `python evaluation/agent_latency.py` | Độ trễ của tác tử lúc thi | — |
| `python evaluation/contest.py <log.json> <scores.csv>` | Bảng xếp hạng và kết quả từng câu | log DRES và bảng điểm của cuộc thi |

Đo lại thật: chạy API ở mục 3 rồi `python evaluation/retrieval.py --run`; với tốc độ model, `python evaluation/model_time.py --run` khi hai worker đã connect (worker phải được push từ mã hiện tại). Thời gian đến khi đủ ảnh đo bằng `python evaluation/search_time.py --run`, cần cả API và hai worker. Kết quả mới ghi ra tệp `*_new.json`, không ghi đè số đã công bố. Thời gian đo lại phụ thuộc GPU được cấp và mạng.

`evaluation/queries.json` chứa 16 đề KIS (sáu mức hint) và nhãn liên quan, gồm đáp án trong đề và mọi frame DRES đã chấm đúng. Log DRES gốc không đưa vào repo vì có tài khoản của đội khác. Bảng phân loại lỗi được tổng hợp thủ công từ nhật ký phiên tác tử, không có script tái lập.

## Ví dụ đầu vào và đầu ra

```powershell
$body = @{ search_mode = '2b'; text = 'hai người đàn ông đang nói chuyện'; limit = 3 } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8100/api/images/search -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

Kết quả (rút gọn, mỗi phần tử còn có đường dẫn ảnh và metadata):

```json
{
  "total": 3,
  "items": [
    {
      "imageID": "day1_Kitchen_15_2116",
      "score": 0.43273654878338136
    },
    {
      "imageID": "day1_Kitchen_20_2923",
      "score": 0.42856789705973425
    },
    {
      "imageID": "day1_Kitchen_14_3225",
      "score": 0.41773614702792394
    }
  ]
}
```

## System architecture

[LaTeX](docs/system_architecture.tex) · [PDF](docs/system_architecture.pdf). Build: `cd docs` rồi `tectonic system_architecture.tex`.

### Temporal Search

Mở tìm kiếm bằng Ctrl+S và chọn **Temporal** (cần index và worker caption Qwen 4B).
Nhập 2–5 sự kiện theo thứ tự, chọn bước làm ảnh đích và khoảng cách theo số vị trí
trong chuỗi frame đã lưu. Ví dụ bước 1 “Người áo xám cầm ấm trà”, bước 2 “Hai
người đối diện, một người rửa chén”, chọn bước 2. Kết quả là ảnh đích. Mở ảnh để
xem các frame bằng chứng của từng bước. Quy hoạch động chọn chuỗi có điểm caption
trung bình cao nhất qua mỗi ảnh đích, trong cùng ngày, nguồn và giờ. Bộ lọc áp dụng
cho ảnh đích. Các điểm là tín hiệu xếp hạng, nên kiểm tra lại chuỗi trước khi nộp.
