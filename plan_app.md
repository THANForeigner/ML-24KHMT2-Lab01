# Plan App - Lab 01 Linear Regression (bản nháp)

> Viết từ đề `Lab 01 - Linear Regression.pdf` (mục 3.4 và 4). Đã đối chiếu với repo và chạy checklist ở mục 5 (2026-11-27).

## 1. Đề yêu cầu gì

App đơn giản (web app, desktop app hoặc giao diện trong notebook) cho phép người dùng:

| # | Yêu cầu trong đề | Bắt buộc |
|---|---|---|
| R1 | Nhập dữ liệu mới hoặc chỉnh giá trị feature để lấy dự đoán từ mô hình đã train | Có |
| R2 | Hiển thị kết quả dự đoán rõ ràng, dễ hiểu | Có |
| R3 | Trực quan hóa xu hướng và quan hệ trong dữ liệu (chart, plot, dashboard) để thấy biến đầu vào ảnh hưởng thế nào tới dự đoán | Có |
| R4 | Thống kê tóm tắt hoặc hiệu năng mô hình (R², RMSE, ...) | Tùy chọn |

Đề còn yêu cầu thêm hai thứ liên quan tới app:

- **Video demo** app (nằm trong file nộp `Group [Group-ID].zip`).
- **Một mục trong report** mô tả app: tính năng chính, giao diện, đầu vào/đầu ra, và cách app dùng mô hình đã train.
- `requirements.txt` phải đủ thư viện để chạy app.

## 2. Phạm vi đề xuất

Giữ app ở mức tối thiểu đủ 4 yêu cầu, không thêm tính năng ngoài đề.

- **Công nghệ:** Streamlit. Repo đã có app trong `app/` (`app.py`, `pages/`, `services/`, `components/`).
- **Mô hình:** chỉ **load** mô hình đã train và lưu sẵn (ví dụ file `.joblib`). App không train lại.
- **Dữ liệu cho biểu đồ:** chỉ dùng tập train (hoặc train + validation). Không đưa tập test vào app.

## 3. Các trang / khu vực

### 3.1 Dự đoán (R1, R2)

- **Chọn mô hình:** dropdown liệt kê các mô hình nhóm đã xây (đề yêu cầu số mô hình ≥ số thành viên).
- **Form nhập feature:**
  - Biến số: slider hoặc ô số, giới hạn theo min/max của tập train.
  - Biến phân loại: dropdown với các mức có trong train.
  - Giá trị mặc định: trung vị (biến số) hoặc mức phổ biến nhất (biến phân loại).
- **Kết quả:**
  - Một con số lớn: giá trị dự đoán của target, kèm đơn vị.
  - Nếu dự đoán vượt miền hợp lệ của target, hiện cảnh báo ngắn giải thích vì sao.

### 3.2 Biến đầu vào ảnh hưởng thế nào (R3)

- **Biểu đồ độ nhạy:** giữ các feature khác cố định theo form ở 3.1, cho một feature chạy hết miền giá trị, vẽ đường dự đoán. Người dùng chọn feature cần xem.
- **Biểu đồ hệ số:** bar chart các hệ số của mô hình đang chọn (thang chuẩn hóa nếu có), để thấy biến nào đẩy dự đoán lên hay xuống.
- **Quan hệ trong dữ liệu:** 1 - 2 biểu đồ từ EDA, ví dụ scatter feature mạnh nhất với target, phân phối target.

### 3.3 Hiệu năng mô hình (R4, tùy chọn)

- Bảng MAE, MSE, RMSE, R² của các mô hình, **đọc từ file kết quả đã lưu** (không tính lại trên test trong app).
- Scatter dự đoán vs thực tế trên validation cho mô hình đang chọn.

## 4. Cách app dùng mô hình đã train

1. Notebook của từng mô hình lưu pipeline (tiền xử lý + mô hình) ra file `.joblib` trong `outputs/<mô hình>/`. Danh sách file nằm trong `app/services/predictor.py`.
2. App load pipeline một lần (cache), nhận một dòng DataFrame từ form, gọi `predict`.
3. Danh sách cột đầu vào của mỗi mô hình lấy từ file metric hoặc từ pipeline, để form và mô hình luôn khớp nhau.

## 5. Checklist

### 5.1 Chạy app

- [x] Cài môi trường sạch từ `requirements-showcase.txt` (đã gồm `requirements.txt`), Python 3.14.
- [x] Chạy `python -m streamlit run app/app.py`, mở được trên trình duyệt.
- [x] Mọi mô hình trong dropdown đều load được, không báo lỗi (6/6).
- [x] **R1:** đổi giá trị trong form thì số dự đoán đổi theo (Piecewise: GPA trước kỳ 2.418 → 3.500 thì dự đoán 2.656 → 3.741, model one-hot).
- [x] **R2:** kết quả hiện rõ; dự đoán ngoài miền hợp lệ có cảnh báo (dự đoán 4.381 hiện cảnh báo ngoài miền 0 - 4).
- [x] **R3:** biểu đồ độ nhạy (đường what-if) hiện đúng cho mô hình đang chọn.
- [x] **R4:** bảng MAE, MSE, RMSE, R² (đã thêm cột MSE). Khớp report với Piecewise, Polynomial, Elastic Net; Ridge và Interaction khác vì app không clip, đã ghi trong report mục 6.4.
- [x] Test của app chạy qua (`tests/test_showcase.py`: 16 passed).
- [x] Ghi lệnh cài đặt và lệnh chạy app vào README (đã có sẵn; cập nhật số Ridge và cột MSE).

### 5.2 Viết mục "Ứng dụng" trong `report.md`

- [x] Chụp ảnh giao diện: 5 ảnh trong `docs/images/app/` (Tổng quan, form nhập, kết quả + what-if, so sánh cùng hồ sơ, bảng hiệu năng).
- [x] **Tính năng chính:** liệt kê theo R1 - R4 (report 6.1).
- [x] **Giao diện:** chèn ảnh chụp, mỗi ảnh một câu mô tả (report 6.2).
- [x] **Đầu vào / đầu ra:** bảng 12 feature (kiểu, miền giá trị) và kết quả trả về (report 6.3).
- [x] **Tích hợp mô hình:** app load pipeline đã lưu từ notebook, không train lại, không dùng tập test (report 6.4).
- [x] **Cách chạy:** đã bỏ khỏi report theo quyết định của nhóm; lệnh chạy nằm trong README.
- [ ] Gắn link video demo (mục 6 ở đây và report 6.5). Để sau.
- [x] Kiểm tra mọi đường dẫn ảnh trong report đều tồn tại (22/22).

## 6. Video demo

<!-- Đính kèm video demo tại đây -->
