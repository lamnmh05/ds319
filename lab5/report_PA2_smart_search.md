# Báo cáo Lab 5 - PA2: Smart Search cho kho thông báo sinh viên

## 1. Mục tiêu

Bài làm này xây dựng một hệ thống Smart Search nhỏ cho kho thông báo sinh viên. Dataset được tự xây theo phương án 2, gồm nhiều loại nội dung như document, announcement, FAQ, image, audio và video. Mục tiêu chính là so sánh keyword search, semantic search, vector database và metadata filtering trên cùng một bộ truy vấn đánh giá.

Code xử lý chính được tách trong thư mục `smart_search`, còn notebook `PA2_Smart_Search.ipynb` dùng để trình bày lại quá trình thí nghiệm.

## 2. Dữ liệu

Dataset nằm trong `data/docs.json`, gồm 40 items. Mỗi item có các field chính:

- `id`, `title`, `type`, `extension`, `category`, `date`
- `desc`, `textData`, `transcript`
- `people`, `organizations`, `tags`, `source`
- `metadata`, gồm các thông tin phụ như `semester`, `location`, `priority`, `deadline`

Bộ truy vấn đánh giá nằm trong `data/query.json`, gồm 20 queries chia thành 4 nhóm:

- `keyword_exact`
- `semantic`
- `metadata_filter`
- `noisy_hard`

Dataset được thiết kế để có cả trường hợp dễ khớp từ khóa và trường hợp cần hiểu nghĩa. Ví dụ, một số nội dung dùng các cặp gần nghĩa như học phí/lệ phí đào tạo, lịch thi/kế hoạch kiểm tra cuối kỳ, thực tập/internship, ký túc xá/nơi ở sinh viên.

Sau khi chạy khảo sát, dataset có 40 items, 19 field sau khi flatten metadata, 17 items có deadline và 15 items thuộc nhóm media. Phân bố theo loại dữ liệu:

| Type | Số lượng |
|---|---:|
| announcement | 11 |
| document | 7 |
| faq | 7 |
| video | 6 |
| image | 5 |
| audio | 4 |

Các category xuất hiện nhiều nhất là học vụ, sự kiện, lịch thi và thư viện. Nhìn chung dữ liệu đủ đa dạng để thử cả tìm kiếm theo nội dung lẫn tìm kiếm có điều kiện theo metadata.

## 3. Tạo trường tìm kiếm

Thay vì chỉ tìm trên `title`, em tạo trường `search_text` bằng cách ghép nhiều field:

`title`, `desc`, `category`, `textData`, `transcript`, `people`, `organizations`, `tags`.

Cách làm này hợp lý hơn với archive đa phương tiện. Với document hoặc announcement, phần `textData` thường chứa nội dung quan trọng nhất. Với audio/video, `transcript` giúp hệ thống tìm được nội dung lời nói. Với image, `desc` và `tags` đóng vai trò mô tả ảnh.

## 4. Keyword Search baseline

Keyword search được dùng làm baseline. Trước khi so khớp, văn bản được normalize về chữ thường, bỏ dấu tiếng Việt và tách token. Điểm của một item dựa trên số token trùng với query, cộng thêm điểm nếu cả cụm query xuất hiện trong `search_text`.

Ưu điểm của cách này là dễ hiểu và chạy nhanh. Nhược điểm là dễ bỏ sót khi người dùng diễn đạt khác với từ trong tài liệu.

## 5. Semantic Search

Semantic search dùng model `paraphrase-multilingual-MiniLM-L12-v2` để tạo embedding cho `search_text` và query. Sau đó hệ thống tính cosine similarity để xếp hạng item.

Cách này phù hợp hơn với các truy vấn diễn đạt tự nhiên, ví dụ người dùng hỏi "xin chỗ ở trong trường" trong khi tài liệu dùng cụm "ký túc xá" hoặc "nơi ở sinh viên".

## 6. Vector Database

Phần vector database dùng ChromaDB. Mỗi item được lưu với:

- document: trường `search_text`
- id: `id` của item
- metadata phẳng: `title`, `type`, `extension`, `category`, `date`, `source`, `semester`, `location`, `priority`, `deadline`

Với dataset nhỏ, tự tính cosine similarity vẫn đủ dùng. Tuy nhiên ChromaDB thể hiện rõ hơn cách một hệ thống thực tế lưu embedding, document và metadata trong cùng một collection để truy vấn lại.

## 7. Metadata Filtering

Metadata filtering được dùng cho các truy vấn có điều kiện rõ, ví dụ chỉ tìm video, chỉ tìm image, tìm theo category hoặc theo nguồn phát hành. Filter giúp giảm nhiễu khi metadata chính xác và người dùng biết rõ phạm vi cần tìm.

Tuy vậy, filter cũng có thể làm mất kết quả đúng nếu metadata bị gán sai hoặc query của người dùng không đủ rõ. Vì vậy trong thực tế có hai hướng:

- filter trước search khi điều kiện rất chắc chắn, ví dụ `type = video`
- search trước rồi lọc khi query còn mơ hồ hoặc metadata chưa đáng tin hoàn toàn

## 8. Kết quả đánh giá

Các bảng kết quả được sinh bằng script:

```bash
python lab5/run_pipeline.py
```

Nếu model embedding đã được tải trước đó, có thể chạy ở chế độ offline cache:

```bash
HF_HUB_OFFLINE=1 python lab5/run_pipeline.py
```

Sau khi chạy, các file CSV nằm trong `lab5/outputs/`:

- `dataset_overview.csv`
- `type_counts.csv`
- `extension_counts.csv`
- `category_counts.csv`
- `missing_rate.csv`
- `keyword_eval.csv`
- `semantic_eval.csv`
- `metadata_filter_eval.csv`
- `chroma_sample.csv`
- `hit_summary.csv`

Kết quả Hit@1 và Hit@5:

| Method | Group | Hit@1 | Hit@5 |
|---|---|---:|---:|
| keyword | overall | 0.90 | 0.95 |
| keyword | keyword_exact | 1.00 | 1.00 |
| keyword | metadata_filter | 1.00 | 1.00 |
| keyword | noisy_hard | 0.80 | 1.00 |
| keyword | semantic | 0.80 | 0.80 |
| semantic_cosine | overall | 0.75 | 0.95 |
| semantic_cosine | keyword_exact | 1.00 | 1.00 |
| semantic_cosine | metadata_filter | 0.60 | 1.00 |
| semantic_cosine | noisy_hard | 0.80 | 0.80 |
| semantic_cosine | semantic | 0.60 | 1.00 |
| semantic_with_metadata_filter | overall | 0.85 | 0.95 |
| semantic_with_metadata_filter | keyword_exact | 1.00 | 1.00 |
| semantic_with_metadata_filter | metadata_filter | 1.00 | 1.00 |
| semantic_with_metadata_filter | noisy_hard | 0.80 | 0.80 |
| semantic_with_metadata_filter | semantic | 0.60 | 1.00 |

Trong 10 query đầu, keyword search sai rõ ở Q009: query hỏi "giấy chứng minh mình đang học tại trường", nhưng Top-1 là SV005 thay vì SV024. Semantic search xử lý Q009 tốt hơn, đưa SV024 lên Top-1. Ngược lại, semantic search bị nhầm Top-1 ở Q006 và Q008, nhưng item đúng vẫn nằm trong Top-5. Điều này cho thấy semantic search không luôn luôn tốt hơn keyword search ở Top-1, nhất là khi dataset nhỏ và query đánh giá có nhiều từ khóa khớp trực tiếp.

Với nhóm metadata filter, khi áp dụng filter trước semantic search, cả 5 query đều đạt Hit@1 = 1.00. Ví dụ Q011 chỉ tìm video về ký túc xá nên kết quả được thu hẹp còn SV020 và SV038, trong đó SV020 đứng đầu. Đây là trường hợp metadata filter giúp giảm nhiễu rất rõ.

## 9. Nhận xét

Về mặt thiết kế, semantic search có lợi thế ở các truy vấn diễn đạt khác từ khóa gốc, nhưng kết quả thực nghiệm cho thấy keyword baseline vẫn rất cạnh tranh trên dataset này. Lý do là nhiều query đánh giá có chứa từ khóa gần với `title`, `desc` hoặc `tags`. Keyword search đạt overall Hit@1 = 0.90, cao hơn semantic cosine ở Hit@1 = 0.75. Tuy nhiên cả hai đều đạt overall Hit@5 = 0.95, nghĩa là tài liệu đúng thường vẫn nằm trong nhóm kết quả đầu.

Metadata filtering giúp cải thiện rõ nhóm truy vấn có điều kiện. Semantic search không filter chỉ đạt Hit@1 = 0.60 trên nhóm metadata_filter, nhưng khi dùng filter thì đạt Hit@1 = 1.00.

Một số lỗi có thể xuất hiện từ ba nguyên nhân chính:

- query quá ngắn hoặc quá mơ hồ
- `search_text` chưa đủ giàu cho image/audio/video
- metadata filter quá chặt làm loại bỏ item đúng

## 10. Kết luận

Bài làm đã xây dựng được pipeline Smart Search hoàn chỉnh cho dataset tự xây: đọc dữ liệu, khảo sát metadata, tạo `search_text`, keyword search, semantic search, ChromaDB, metadata filtering và đánh giá Hit@1/Hit@5. Kết quả không cho thấy semantic search luôn thắng keyword search, nhưng semantic search có ích ở các câu hỏi diễn đạt khác từ khóa. Metadata filtering là phần cải thiện rõ nhất khi query có điều kiện cụ thể.

Nếu cần nộp PDF, có thể mở file Markdown này trong VS Code và export sang PDF, hoặc copy nội dung sang Word/Google Docs rồi lưu PDF.
