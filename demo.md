# Kịch bản demo ứng dụng dự đoán GPA

Dùng bản **React** hiện tại của nhóm, gồm ba trang: **Tổng quan**, **Thử dự đoán**, **So sánh**.
Mỗi đoạn dưới đây có thao tác và lời nói gợi ý; có thể nói theo cách của mình.

## 1. Chạy app trước khi quay

Mở terminal tại thư mục gốc repo, nơi có `README.md`.
Cần Python 3.11 trở lên, Node.js 22.14 trở lên và đầy đủ dữ liệu, model trong bản clone.
Không cần chạy lại notebook hay train model.

**Lần đầu**, chạy lần lượt:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-web.txt -e .
cd frontend
npm ci
npm run build
cd ..
```

Trên Windows, dùng `python` thay `python3` và `.venv\Scripts\activate` thay lệnh `source`.

**Khởi động app** từ thư mục gốc, trong terminal đã kích hoạt `.venv`:

```bash
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Giữ terminal này mở, rồi vào **http://127.0.0.1:8000** bằng trình duyệt.
Những lần sau chỉ cần kích hoạt `.venv` và chạy lệnh khởi động.
Nhấn `Ctrl+C` trong terminal để dừng app khi quay xong.

Nếu đã dùng Docker Desktop, có thể mở Docker rồi chạy `docker compose up --build -d --wait` tại thư mục gốc và vào **http://localhost:8080**.
Chỉ chọn một cách chạy; kịch bản bên dưới giống nhau.

Trước khi quay: mở rộng cửa sổ trình duyệt, chọn trang **Tổng quan**, để thanh bên mở và chọn chế độ sáng cho dễ nhìn.
Tải lại trang một lần để đặt lại hồ sơ và kết quả; sau đó làm theo đúng thứ tự, chỉ bấm **Dữ liệu mẫu** một lần ở bước 3.

## 2. Giới thiệu tại trang Tổng quan

**Thao tác:** Chỉ vào số lượng mô hình, đầu vào và dữ liệu validation; cuộn xuống giới thiệu sáu thẻ mô hình rồi trở lại đầu trang.

**Lời nói:**

> Chào thầy và các bạn, đây là ứng dụng dự đoán GPA cuối học kỳ của nhóm mình.
> Từ hồ sơ học tập và thói quen sử dụng AI, mình có thể thử một dự đoán, thay đổi đầu vào và so sánh kết quả giữa các mô hình.
> App dùng lại sáu mô hình đã huấn luyện sẵn: Simple, Interaction, Piecewise, Polynomial, Ridge và Elastic Net.
> Có 12 thông tin đầu vào và 7.500 mẫu validation để đối chiếu hiệu năng.
> Bây giờ mình thử một hồ sơ nhé.

## 3. Nhập hồ sơ và dự đoán

**Thao tác:**

1. Bấm **Mở phòng thí nghiệm**; kiểm tra mô hình đang chọn là **Interaction** ở thanh trên cùng.
2. Bấm **Dữ liệu mẫu** đúng một lần.
3. Cuộn qua ba nhóm **Thông tin học tập**, **Thói quen sử dụng AI**, **Bối cảnh cá nhân** để người xem thấy các ô nhập.
4. Bấm **Dự đoán với Interaction**, chờ ô GPA và biểu đồ hiện ra.

**Kết quả để đối chiếu:** Hồ sơ mẫu đầu tiên có GPA trước kỳ `3.398`, giờ tự học `10.35`, giờ AI `21.26`; Interaction dự đoán khoảng **3.503**.
Nếu trình duyệt hiển thị dấu phẩy thập phân thì `3,398` tương ứng `3.398`.

**Lời nói:**

> Mình dùng dữ liệu mẫu để có sẵn một hồ sơ đầy đủ.
> Các thông tin gồm GPA trước kỳ, giờ tự học, năm học, nhóm ngành, cách dùng AI và bối cảnh cá nhân.
> Mình có thể sửa trực tiếp các ô số hoặc chọn trong danh sách.
> Sau khi bấm dự đoán, kết quả hiện ở bên phải, làm tròn đến ba chữ số thập phân.
> Với hồ sơ này, mô hình ước lượng GPA khoảng 3,503.

## 4. Thay đổi đầu vào và xem what-if

**Thao tác:**

1. Giữ **Interaction**, đổi **Giờ tự học truyền thống** từ `10.35` thành `20`.
2. Chỉ vào thông báo đầu vào đã thay đổi: kết quả cũ vẫn còn cho đến khi chạy lại.
3. Trong **Biến khảo sát**, chọn **Giờ tự học truyền thống**.
4. Bấm **Dự đoán với Interaction**; kết quả mới khoảng **3.635**.
5. Chỉ vào đường dự đoán và chấm cam trên biểu đồ **Khi một biến thay đổi**.

**Lời nói:**

> Giờ mình giữ các thông tin khác và đổi giờ tự học thành 20.
> App nhắc rằng đầu vào đã thay đổi, nên mình cần bấm dự đoán lại.
> Kết quả mới khoảng 3,635.
> Biểu đồ what-if cho mình xem dự đoán khi thay đổi riêng số giờ tự học, còn các thông tin khác giữ nguyên theo hồ sơ vừa chạy.
> Chấm cam đánh dấu hồ sơ đó trên đường dự đoán.
> Đây là cách mô hình phản ứng với đầu vào, chưa thể kết luận tăng giờ học chắc chắn làm GPA thực tế tăng như vậy.

## 5. Đổi mô hình và thử Simple

**Thao tác:**

1. Bấm tên mô hình trên thanh trên cùng, chọn **Simple**.
2. Trong **Biến hồi quy đơn**, chọn **M03 · GPA trước học kỳ**, rồi bấm **Dự đoán với Simple · M03**.
3. Chỉ vào các ô có ghi **Không dùng trong mô hình này**.
4. Chọn **M01 · Giờ dùng AI mỗi tuần**, bấm dự đoán lại để minh họa đổi biến.
5. Trả về **M03**, rồi chọn lại mô hình **Interaction** để chuẩn bị bước tiếp theo.

**Lời nói:**

> Khi đổi mô hình, hồ sơ mình vừa nhập vẫn được giữ lại.
> Riêng Simple chỉ dùng một biến cho mỗi lần dự đoán.
> M03 dùng GPA trước học kỳ, còn M01 dùng giờ AI mỗi tuần.
> Các ô còn lại vẫn được giữ trong hồ sơ, nhưng có ghi rõ là không được mô hình này sử dụng.
> Mình cũng có thể chọn M02 cho giờ tự học, M04 cho số công cụ hoặc M05 cho mức phụ thuộc AI.

## 6. Minh họa cảnh báo GPA ngoài thang điểm

**Thao tác:** Giữ các lựa chọn khác của hồ sơ mẫu, dùng **Interaction** và sửa ba ô:

| Ô nhập | Giá trị |
| --- | --- |
| GPA trước học kỳ | `3.998` |
| Giờ tự học truyền thống | `35` |
| Giờ dùng AI mỗi tuần | `0` |

Bấm **Dự đoán với Interaction**, chờ kết quả khoảng **4.352**.
Cuộn xuống dưới biểu đồ để chỉ vào cảnh báo **GPA ngoài miền**.

**Lời nói:**

> Mình thử thêm một trường hợp để xem app xử lý dự đoán vượt thang điểm thế nào.
> Kết quả ở đây vượt 4, nên app hiện cảnh báo và giữ nguyên giá trị mô hình trả về.
> App không tự kéo điểm xuống 4.
> Con số này giúp mình thấy giới hạn của mô hình, chứ không phải điểm GPA hợp lệ mà sinh viên sẽ đạt được.

## 7. So sánh dự đoán và hiệu năng

**Thao tác:**

1. Bấm **So sánh** ở thanh bên; chỉ vào phần tóm tắt hồ sơ vừa nhập.
2. Để **Biến thể Simple** là **M03**, bấm **So sánh 6 mô hình** và chờ đủ sáu dòng kết quả.
3. Chỉ vào biểu đồ cột, bảng GPA và trạng thái dự đoán ngoài khoảng 0-4.
4. Cuộn xuống **Hiệu năng trên tập validation**, chờ bảng chỉ số tải xong.
5. Cuộn tiếp đến **Thực tế so với dự đoán**, đổi **Mô hình trên biểu đồ** từ Interaction sang **Ridge**.

**Lời nói:**

> Trang So sánh dùng lại đúng hồ sơ mình vừa nhập.
> Khi bấm nút, cả sáu mô hình cùng dự đoán trên hồ sơ này, nên mình dễ quan sát sự khác nhau.
> GPA dự đoán cao hơn không có nghĩa là mô hình chính xác hơn.
> Để xem chất lượng dự đoán, mình nhìn bảng validation bên dưới: MAE và RMSE càng thấp càng tốt, còn R bình phương càng cao càng tốt.
> Simple không được chấm ở bảng này vì model đã học cả train và validation; đánh giá lại trên đó sẽ không công bằng.
> Biểu đồ cuối đối chiếu GPA thực tế với GPA dự đoán trên validation.
> Mỗi chấm là một mẫu; càng gần đường chéo thì dự đoán càng sát giá trị thực tế.
> Biểu đồ hiển thị 800 mẫu, còn các chỉ số phía trên được tính trên đủ 7.500 mẫu.

## 8. Kết thúc

**Thao tác:** Có thể bấm **Chế độ** để đổi sáng/tối, thử **Thu gọn** rồi mở lại thanh bên và quay về **Tổng quan**.

**Lời nói:**

> Vậy là mình đã thử nhập hồ sơ, dự đoán GPA, xem what-if và so sánh các mô hình.
> Ứng dụng dùng dữ liệu sinh viên tổng hợp, nên kết quả chỉ để tham khảo và khám phá các kịch bản, không chứng minh AI làm tăng hay giảm GPA.
> Phần demo của nhóm mình đến đây là hết, cảm ơn thầy và các bạn đã theo dõi.

---

**Lưu ý cho người quay:** Mục VI trong PDF mô tả bản Streamlit tự cập nhật kết quả.
Kịch bản này theo bản React trong README: nút là **Dữ liệu mẫu**, phải bấm dự đoán/so sánh để cập nhật, Simple vẫn hiện đủ hồ sơ và bảng validation hiện **MAE, RMSE, R²**.
Đã chạy bản React trực tiếp bằng Python và kiểm tra các luồng trên giao diện trước khi viết; cách Docker chưa được chạy xác nhận trong lần này do Docker daemon chưa bật.
