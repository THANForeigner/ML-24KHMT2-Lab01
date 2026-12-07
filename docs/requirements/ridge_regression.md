Ridge Regression
1. Cơ sở lựa chọn (Data-driven)
• EDA (T28) cho thấy dữ liệu gốc chưa có đa cộng tuyến nghiêm trọng: max VIF = 2,7678, design matrix full rank (40/40). Condition number giảm từ 289,438 xuống 4,320 sau chuẩn hóa. Vì vậy, Ridge không phải là giải pháp bắt buộc cho dữ liệu gốc.
• Khi thêm AI Hours², pairwise VIF giữa H và H² tăng lên 7,8259; centering giảm còn 2,3266 (T35). Các polynomial và interaction terms bổ sung có thể tạo thêm tương quan giữa predictor. Đây là cơ sở chính để kiểm tra L2 regularization.
• EDA ghi nhận 188 residual chuẩn hóa có |r| > 3 và 1.641 mẫu bị flag theo Cook’s Distance. Ridge có thể giảm độ biến động của hệ số khi thay đổi tập huấn luyện, nhưng không trực tiếp xử lý outlier hay heteroscedasticity.
Mục tiêu: giữ thông tin của các feature có ý nghĩa, kiểm tra liệu L2 penalty có giúp hệ số ổn định hơn và duy trì hoặc cải thiện khả năng tổng quát hóa so với OLS.
2. Feature Engineering Groups	
Shared raw input: A + B + C + D theo tab Attribute chọn (12 feature gốc). D là nhóm ablation; loại Exam Anxiety nếu chưa có tại thời điểm dự đoán.
E0 – Shared preprocessing: chọn cột, One-Hot Encoding với reference category, centering và StandardScaler fit trong train/CV. Không phải input mới.
E1 – Polynomial Features (ưu tiên): Hc = H − mean_train(H), Hc²; Pc = P − mean_train(P), Pc² (tùy chọn). H = Weekly_GenAI_Hours, P = Pre_Semester_GPA. Hc² thêm 1 term, Pc² thêm 1 term nếu chọn. Lý do: quan hệ phi tuyến và ceiling effect; centering giảm VIF.
E2 – Interaction Features (ưu tiên): Hc × Use Case dummy (4 terms), Hc × Prompt Skill dummy (2), Use Case dummy × Prompt Skill dummy (8). Giữ main effects. Lý do: mở rộng khả năng biểu diễn và kiểm tra L2 shrinkage khi các terms có thể tương quan.
E3 – Piecewise/Spline Features (optional, mở rộng): max(0, H − k) theo knots chọn bằng train CV; không đưa vào R3 mặc định. Nếu thử, phải so sánh với OLS trên cùng feature set.
L2 regularization thuộc estimator, không phải Feature Engineering. Không yêu cầu người dùng nhập các biến E0–E3.
