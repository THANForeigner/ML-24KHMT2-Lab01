Piecewise Linear Regression
1. Cơ sở lựa chọn (Data-driven)
• EDA (T23) chia AI Hours thành bốn nhóm train tương đối cân bằng: 0–2,39 (8.760 mẫu), 2,39–5,8 (8.742), 5,8–11,692 (8.748), 11,692–40 (8.750). Mean GPA Change lần lượt là 0,18737; 0,20513; 0,22908; 0,18915. Xu hướng này tạo cơ sở thử các độ dốc khác nhau theo khoảng giờ.
• Weekly GenAI Hours có skewness = 1,6062 (T35). Knots dựa trên quantile train là ứng viên hợp lý để phân bổ mẫu giữa các đoạn; không đồng nghĩa các quantile là change points thật.
• T18 ghi nhận 9,63% train có Post GPA = 4,0. Có thể thử spline trên Pre GPA để biểu diễn thay đổi độ dốc ở vùng GPA cao. Spline không tự áp đặt giới hạn 4,0.
Mục tiêu: kiểm tra liệu linear splines có mô hình hóa quan hệ linh hoạt hơn quadratic toàn cục mà vẫn tuyến tính theo các hệ số hồi quy.
2. Feature Engineering Groups
Shared raw input: A + B + C + D theo tab Attribute chọn (12 feature gốc). D là nhóm ablation; loại Exam Anxiety nếu chưa có tại thời điểm dự đoán.
E0 – Shared preprocessing: One-Hot Encoding, imputation nếu cần, xác định knots trên training fold. H = Weekly_GenAI_Hours; P = Pre_Semester_GPA.
E3 – Piecewise/Spline Features (trọng tâm): z1 = max(0, H − k1), z2 = max(0, H − k2), z3 = max(0, H − k3). Ứng viên k1=2,39; k2=5,8; k3=11,692 giờ từ train EDA T23; nếu dùng quantile-based knots thì tính lại trong từng training fold. Giữ H để học độ dốc ban đầu.
E3 mở rộng: max(0, P − kP) với knot Pre GPA được chọn trên train CV để khảo sát ceiling effect; không khẳng định đây là ngưỡng thật.
E2 – Interaction Features (optional cho S4): H × Use Case dummy và các zi × Use Case dummy; giữ H, zi và Use Case main effects. Cho phép độ dốc của mỗi đoạn khác nhau theo mục đích sử dụng AI.
E1 – Polynomial: không dùng trong benchmark spline riêng; so sánh với Polynomial OLS trên cùng main effects. Các hinge/interaction terms được pipeline tự tính, không phải input UI.

