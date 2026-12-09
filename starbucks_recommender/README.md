# Starbucks Drink Recommendation System

Ứng dụng Streamlit khuyến nghị đồ uống theo tâm trạng, khẩu vị và lịch sử thích.

## Yêu cầu
- Windows 10/11, Python 3.11 hoặc 3.12, kết nối mạng để cài thư viện.
- Starbucks nutrition CSV (người dùng cung cấp; không kèm dữ liệu giả).

## Chạy trên Windows
1. Giải nén ZIP, mở thư mục dự án trong File Explorer.
2. Cài Python từ python.org, đánh dấu **Add python.exe to PATH**.
3. Đặt CSV vào `data/starbucks.csv` hoặc tải CSV qua giao diện.
4. Nhấp đúp `run_windows.bat`. Lần đầu sẽ tạo `.venv` và cài thư viện.
5. Mở `http://localhost:8501` nếu trình duyệt không tự bật.

Hoặc mở PowerShell tại thư mục dự án:
```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Nếu `py` không tồn tại, cài Python Launcher hoặc thay bằng `python`.

## Dữ liệu
Hỗ trợ các cột phổ biến của Starbucks nutrition: `Beverage`, `Beverage_category`, `Beverage_prep`, `Calories`, `Sugars (g)`, `Caffeine (mg)`, `Total Fat (g)`, `Protein (g)`, `Total Carbohydrates (g)`. Tên cột được chuẩn hóa, giá trị như `150 mg` được phân tích thành số. Những giá trị không có được giữ trống.

Nguồn tham khảo để tìm dữ liệu: https://www.kaggle.com/datasets (tìm "Starbucks nutrition"). Hãy kiểm tra giấy phép và các cột thực tế trước khi sử dụng.

## Mô hình
- Đặc trưng: numeric nutrition + one-hot danh mục; MinMaxScaler; vector normalization.
- Khi có đồ uống thích: hồ sơ người dùng là trung bình vector đồ uống đã thích, cosine similarity với từng đồ uống; điểm cuối = 0.55*cosine + 0.45*độ hợp sở thích.
- Cold-start: chưa có thích, xếp hạng theo mức hợp quy tắc tâm trạng và nhu cầu.
- Điểm 0–100 **không phải xác suất, độ chính xác hay tác dụng cải thiện tâm trạng**.
- Quy tắc tâm trạng là giả định thiết kế, cần khảo sát người dùng để kiểm chứng.
- Caffeine không được đo thì không thể xác nhận là không caffeine; bộ lọc nghiêm ngặt loại các giá trị thiếu.
- Hệ thống không thay thế tư vấn y tế.

## Đánh giá
Tải CSV phản hồi **thật** gồm `session_id,drink_id,rank,liked` trong tab Đánh giá. Mỗi phiên tương ứng một danh sách hiển thị. Kết quả là metric dựa trên impression đã được phản hồi, **không phải đánh giá ngoài mẫu**. Để có kiểm định ngoài mẫu đúng nghĩa, thu thập tương tác theo thời gian, tách train/test theo người dùng hoặc thời gian và đánh giá trên tương tác chưa dùng xây hồ sơ.

## Hạn chế
- Dataset nutrition không có nhãn tâm trạng hoặc rating thực tế.
- Một số trường có thể thiếu, điểm sở thích dùng giá trị trung tính khi thiếu; nên kiểm tra tỷ lệ thiếu.
- `liked` và history chỉ lưu trong `st.session_state`, mất khi phiên kết thúc.
- Chưa có tài khoản, database, mô hình collaborative filtering hoặc tích hợp API Starbucks.
