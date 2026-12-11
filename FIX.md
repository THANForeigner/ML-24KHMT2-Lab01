
PHẦN C: ĐỐI CHIẾU REPORT VỚI MỤC 3 "PROJECT REQUIREMENTS" CỦA ĐỀ (lab01 - linear.pdf)

Kết luận: report đã có đủ 3.1 - 3.4.
Hai lỗ hổng lớn nhất: mục 5 không trả lời RQ1/RQ2, và bảng so sánh 4.1/4.2 không cùng điều kiện (clip, tập fit).
Phần còn lại là thừa chữ, gây khó hiểu, hoặc trông như chưa làm xong.
Report hiện 35 trang, đề khuyến nghị 10 - 20 trang.

1. [Cao] Dọn phần chưa hoàn thiện (Mục 6, 7, Phụ lục)
   Xóa toàn bộ "Phụ lục: Vấn đề cần nhóm xác nhận trước khi nộp" (danh sách việc nội bộ).
   Xóa dòng "(Nhóm bổ sung các tài liệu lý thuyết...)" ở Mục 7.
   Gắn link video ở 6.5.
   Chụp lại Hình 6.4, 6.5 rồi bỏ chú thích "ảnh chụp trước khi cập nhật Ridge".
   Chốt app nào được nộp (Streamlit hay frontend/backend) để report và video khớp nhau.
   Xong khi: grep "gắn link sau", "Nhóm bổ sung", "trước khi cập nhật" không còn kết quả.

2. [Cao] Sửa bảng so sánh (Mục 4.1, 4.2, 6.4) - yêu cầu 3.3 "Compare the performance"
   Nguồn số: outputs/report_tables/unified_benchmark_val_test.csv của Ngọc (sau khi sửa D1).
   Bảng này có cả 6 mô hình fit trên train, đủ MAE, MSE, RMSE, R², cả Raw và Clipped, trên validation và test.
   Bảng chính 4.1/4.2 dùng Raw (cùng điều kiện cho 6 mô hình), thêm một cột RMSE Clipped.
   Bỏ cột "Fit trên" ở 4.2 và các ô "-" (bảng mới đã đủ số), bỏ luôn Phụ lục #2, #4, #5.
   Viết lại "Nhận xét chung" theo thứ hạng Raw (câu "ba vị trí kế tiếp là I3, Ridge, EN" chỉ đúng vì clip khác nhau).
   Bỏ dòng "Tham khảo ngoài: Amanda & Hendrastuty" ở 4.2: mô hình khác, split khác, trái yêu cầu chỉ diễn giải từ kết quả mô hình của nhóm.
   Rút gọn 6.4 điểm 5 sau khi bảng đã thống nhất.

3. [Cao] Viết lại Mục 5 (Kết luận) - yêu cầu 3.3 "Interpret results"
   Thêm một đoạn trả lời RQ1 và một đoạn trả lời RQ2, mỗi đoạn có số liệu. Số đã có đủ, không cần chạy thêm:
   RQ1 (T29 của EDA, OLS main effects, validation):
   - Chỉ Pre GPA (E1): RMSE 0.18234, R² 0.864.
   - Nhóm A học tập (E2): RMSE 0.16256, R² 0.892.
   - Thêm nhóm AI và các biến còn lại (E3): RMSE 0.15711, R² 0.899, tức RMSE giảm 0.0054, R² tăng 0.007.
   - Thêm tương tác giờ AI × Use Case và Use Case × Prompt Skill (I3, S6): R² khoảng 0.91 (lấy số Raw từ bảng của Ngọc).
   - Ghi rõ trong report: E3 thêm cả nhóm C và D, không chỉ nhóm B.
   RQ2:
   - Có phi tuyến nhưng nhỏ: Hc² partial R² 0.011 (4.3); hinge giờ AI chỉ giảm CV RMSE 0.0012 và 0.0002 (Piecewise).
   - Phụ thuộc Use Case: H × U giảm CV RMSE 0.0063, lớn nhất trong 25 cặp ở bảng sàng lọc của Ngọc (D2).
     Độ dốc ở Direct Answer khoảng -0.013 GPA/giờ, các Use Case khác dương rất nhỏ (4.4).
   - Gần như không phụ thuộc Prompt Skill: H × K chỉ giảm 0.000013.
   Dòng Elastic Net đang ghi "Notebook chỉ nêu giới hạn", cần một kết luận thật (35/54 hệ số, thực chất là Lasso, vi phạm tính phân cấp).
   Bỏ câu meta "Phần này chỉ tổng hợp từ các nhận xét... trong notebook".

4. [Trung bình] Sửa Mục 1 - yêu cầu 3.1
   Động lực mới có 2 câu: thêm 1 - 2 câu về việc kết quả dùng để làm gì, cho ai.
   Thống nhất cột "Xử lý" (đang lẫn Linear, Numeric (raw input), Binary, One-hot).
   Cột "Lý do lựa chọn" bỏ các câu dựa trên kiến thức ngoài dữ liệu (ví dụ "tự học nhiều thường tăng GPA nhiều hơn") và các câu nêu kết quả EDA trước khi EDA được trình bày.
   Sửa câu "đánh giá bằng cùng hai chỉ số RMSE và R²" cho khớp Mục 4 (dùng 4 chỉ số).

5. [Trung bình] Rút gọn Mục 2.5 và Mục 3 - yêu cầu 3.2 "justify design decisions"
   Thêm cột "Trả lời RQ nào" vào bảng tổng hợp đầu Mục 3 (đề yêu cầu nêu lựa chọn khớp với mục tiêu thế nào).
   Mỗi mô hình theo khung: Ý tưởng (1 - 2 câu) -> Cơ sở từ EDA -> Đặc trưng (1 dòng) -> Biến thể và cách cn (bảng) -> Mô hình chọn (1 dòng).
   Gộp "Mục tiêu" + "Ý tưởng", gộp "Feature Engineering" + "Biến".
   Xóa các chữ "theo kế hoạch", "ngoài kế hoạch", "tùy chọn, không thử", "Bản cài đặt rộng hơn kế hoạch".
   Quy tắc 1-SE chỉ định nghĩa một lần ở bảng thuật ngữ 2.3.
   Số liệu chi tiết (ΔCV, F, p, partial R²) chỉ giữ 1 - 2 số chính trong Mục 3, còn lại trỏ về 4.3.
   Sửa mâu thuẫn:
   - Knot giờ AI: 2.5 ghi 2.39 / 5.8 / 11.692, 3.4 ghi 2.39 / 5.78 / 11.73. Lấy số đúng từ outputs/piecewise.
   - Piecewise dùng Dependency, Anxiety như điểm số, trái quy ước one-hot ở Mục 1 và 2.5: giải thích hoặc ghi rõ là ngoại lệ.
   - Elastic Net có l1_ratio = 1.0 (Lasso): nói ngay ở câu đầu 3.6 và trong bảng tổng hợp.
   - Polynomial ghi "5-fold CV... chọn validation MSE thấp nhất": nói rõ chọn bằng cái nào.
   - Ridge chọn α trên validation, các mô hình khác chọn bằng CV: thêm một câu lý do.
   - 3.6 "thêm nhiều term tương tác và đa thức": EN3 chỉ có thêm Hc².
   Chuyển câu về clip trong app ở cuối 3.2 sang 6.4.

6. [Trung bình] Từ ngữ, ký hiệu (toàn bài)
   Mã T19, T35, F53... không được giải thích trong report: giải thích một lần kèm đường dẫn notebook EDA, hoặc thay bằng số liệu/tên hình.
   Một quy ước cho giờ AI: ký hiệu H/Hc trong công thức và bảng, "giờ AI" trong câu văn. Bỏ "GenAI Hours", "H²" (dùng Hc²).
   3.3 không định nghĩa lại H, U, K, P, S (đã có ở 2.5).
   Thống nhất tên biến thể: "không clip / có clip", "không có nhóm D / có nhóm D" thay cho "Bản A/B", "Version 1/2", "S6+".
   Thêm "partial R²", "đóng góp có điều kiện", "CV ghép cặp" vào bảng thuật ngữ 2.3, hoặc viết thẳng ra.
   Xóa đường dẫn file khỏi văn bản (scripts/*.py, outputs/*.csv, run id).
   Thu gọn bảng quy ước 2.5, bớt trích dẫn học thuật (Nelder, Stevens, Iacobucci, Echambadi) nếu không cần thiết.
   Sửa câu:
   - "Kết quả: đúng về ổn định, không đúng về sai số." -> "Giả thuyết đúng một nửa: hệ số ổn định hơn, nhưng RMSE kém OLS 0.001."
   - "G1 bị bác bỏ về mặt thực tiễn" -> "H × K gần như không giảm sai số (CV giảm 0.00001) nên bị loại."
   - "Bậc 4 vẫn kém I3..., vì mô hình đa thức không có tương tác" -> "có thể do..." (chưa kiểm chứng nguyên nhân).
   Mỗi câu một dòng trong report.md, không dùng em dash.

7. [Thấp] Rút gọn Mục 4.3, 4.4
   4.3 phần Ridge: 6 bullet dày số, giữ 3 ý chính.
   4.4: chỉ giữ hệ số Ridge và bảng độ dốc I3; bỏ danh sách hệ số Elastic Net (lặp ý).

8. [Cuối] Dựng lại PDF từ report_latex/ và đếm trang
   Xong khi: khoảng 20 trang trở xuống, hình không vỡ layout.

Thứ tự: D1 trước 2 và 3. Sau đó 1, 2, 3 làm song song. 5, 6, 7 làm sau 2 và 3. 8 làm cuối.

PHẦN D: DÙNG DỮ LIỆU MỚI CỦA NGỌC (README_CHANGES.md, outputs/report_tables/)

Ba bảng Ngọc thêm là nguồn số cho C2, C3 và mục 2.4. Trước khi chép số, sửa 1 lỗi trong script.

1. [Cao] Sửa script rồi chạy lại (scripts/evaluate_all_models_unified.py, generate_report_metrics.py)
   - Ridge: script dùng mô hình cũ alpha = 517.9, không có Anxiety (val raw 0.16076).
     Đổi sang outputs/ridge/models/ridge_pipeline.joblib (α = 268.3, 54 term). Xong khi val raw 0.15043, val clip 0.14788.
   - Piecewise: script nạp s6_train_only.joblib, là bản ordinal 52 term (val raw 0.14671).
     Đổi sang S6 one-hot (final_model_onehot.json). Xong khi val raw 0.14607, test raw 0.14497.
   - Polynomial: script ghi Ridge α = 0.0001, metrics.json và report ghi khác (Phụ lục #1). Chốt một tên; số không đổi (val 0.156361).

2. [Trung bình] Mục 2.4: thêm bảng sàng lọc tương tác (eda_interaction_screening.csv)
   Thêm bảng top 5 (hoặc hình systematic_interaction_screening_top10.png) và 2 - 3 câu ở cuối 2.4:
   25 cặp, mỗi cặp thêm riêng vào OLS 12 biến gốc, 5-fold CV trên train.
   Chỉ 2 cặp giảm RMSE rõ: H × U (0.0063) và U × K (0.0032); cặp thứ ba 0.0005, còn lại dưới 0.00025.
   Gần như mọi p-value < 0.001 vì n = 35,000, nên đọc theo ΔRMSE.
   Mục 3.3 trỏ về bảng này làm căn cứ chọn tương tác.

3. [Trung bình] Mục 3.3, 3.6: tiêu chí chọn mô hình (model_selection_stats.csv)
   Giữ quy tắc 1-SE làm tiêu chí duy nhất, như report đang làm.
   Interaction có thể thêm một câu: I3 so với I4 có paired t-test p = 0.18 và BIC thấp hơn (-133536 so với -133533).
   Elastic Net không viết "p > 0.05 và BIC thấp hơn" như README_CHANGES:
   cấu hình được chọn (alpha = 0.001, l1 = 1.0) có p = 0.039, và BIC thấp nhất trong ngưỡng 1-SE là l1 = 0.5.
