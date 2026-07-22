# Movie Recommender System

Hệ thống gợi ý phim nội dung tương đồng (content-based recommender), xây dựng trên bộ dữ liệu **TMDB 5000 Movie Dataset**. Notebook tiền xử lý dữ liệu phim, tạo vector đặc trưng bằng hai cách tiếp cận (CountVectorizer/TF-IDF và Sentence-Transformer embeddings), tính độ tương đồng cosine, rồi đánh giá chất lượng gợi ý bằng Precision@k, Recall@k, DCG@k, NDCG@k.

## Nội dung notebook

`movie_recommender_system.ipynb`:

1. **Load dữ liệu** — đọc `tmdb_5000_movies.csv` và `tmdb_5000_credits.csv`, merge theo `title`.
2. **Làm sạch & tiền xử lý** — chọn cột cần thiết (`movie_id, title, overview, genres, keywords, cast, crew`), parse các cột dạng chuỗi JSON (`genres`, `keywords`, `cast`, `crew`) bằng `ast.literal_eval`, lấy 3 diễn viên đầu và đạo diễn, loại khoảng trắng trong tên để tránh trùng token.
3. **Tạo cột `tags`** — nối `overview + genres + keywords + cast + crew` thành một chuỗi văn bản mô tả phim, chuyển về chữ thường.
4. **Vector hoá văn bản**:
   - `CountVectorizer` (bag-of-words, max 5000 từ, loại stopword tiếng Anh)
   - `TfidfVectorizer` (tương tự, dùng TF-IDF)
   - `SentenceTransformer('all-MiniLM-L6-v2')` — sinh embedding ngữ nghĩa cho cột `tags`
5. **Tính độ tương đồng** — `cosine_similarity` trên các embedding/vector để ra ma trận tương đồng giữa các phim.
6. **Hàm gợi ý** — `recommend(movie)` trả về 5 phim tương đồng nhất với phim đầu vào.
7. **Đánh giá** — dựng ground-truth bằng ngưỡng similarity, rồi tính Precision@5, Recall@5, DCG@5, NDCG@5 trên tập test (`train_test_split`).
8. **Lưu artefact** — `pickle.dump` ra `movies.pkl`, `movie_dict.pkl`, `similarity.pkl` để dùng cho ứng dụng gợi ý (ví dụ Streamlit app).

## Dữ liệu

Bộ dữ liệu TMDB 5000 (movies + credits) — dataset công khai phổ biến trên Kaggle (`tmdb/tmdb-movie-metadata`). Notebook được viết để chạy trên Google Colab/Kaggle, đọc file CSV từ `/content/drive/MyDrive/tmdb/`. Khi chạy ở môi trường khác, chỉnh lại đường dẫn tới hai file `tmdb_5000_movies.csv` và `tmdb_5000_credits.csv`.

## Cài đặt

```bash
pip install numpy pandas scikit-learn nltk sentence-transformers huggingface_hub matplotlib
```

## Sử dụng

1. Tải hai file CSV của bộ TMDB 5000 vào cùng thư mục (hoặc chỉnh lại đường dẫn trong notebook).
2. Chạy notebook từ đầu đến cuối. Khi tới bước `login(...)`, nhập Hugging Face access token của bạn khi được hỏi (không hard-code token vào code).
3. Gọi thử:
   ```python
   recommend("Avatar")
   ```
4. Ba file pickle sinh ra (`movies.pkl`, `movie_dict.pkl`, `similarity.pkl`) có thể nạp lại để phục vụ gợi ý mà không cần chạy lại toàn bộ pipeline.

## Ghi chú

- Notebook vốn được viết để chạy trên Google Colab (`google.colab.drive`) và có metadata của Kaggle — nếu chạy local, có thể bỏ qua cell `drive.mount(...)`.
- Không commit các file `.pkl` (có thể khá nặng) hoặc bộ CSV gốc nếu không cần thiết — nên thêm vào `.gitignore`.
