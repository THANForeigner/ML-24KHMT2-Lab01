Elastic Net Regression
1. Cơ sở lựa chọn (Data-driven)
• EDA (T19–T20) cho thấy predictive signal không đồng đều: Pre GPA có Pearson = 0,92641, trong khi Tool Diversity = 0,02596 và AI Dependency, Exam Anxiety có Spearman lần lượt −0,0094, −0,0135. Cần kiểm tra giá trị đóng góp có điều kiện thay vì loại feature chỉ dựa trên correlation.
• One-Hot Encoding làm 12 feature gốc tăng thành 39 predictor terms; riêng Dependency và Anxiety có 18 dummy terms (46,2%). Khi thêm polynomial và interaction ưu tiên, số terms có thể tăng lên 54–55. Đây là cơ sở để nghiên cứu mô hình thưa hơn, không phải bằng chứng dataset có dimensionality quá cao.
• EDA (T29, T35) ghi nhận RMSE giảm từ 0,16256 (Academic OLS) xuống 0,15711 (Full OLS) và 0,15632 khi thêm centered AI Hours². Nhóm feature bổ sung có giá trị tổng hợp, nhưng chưa biết term nào thực sự cần thiết.
Mục tiêu: kết hợp L1 (có thể đưa coefficient về 0) và L2 (shrinkage) để kiểm tra khả năng giảm số predictor terms mà vẫn duy trì hiệu năng; L2 hỗ trợ ổn định khi các feature liên quan với nhau.
2. Feature Engineering Groups
Shared raw input: A + B + C + D theo tab Attribute chọn (12 feature gốc). Dùng cùng candidate inputs với Ridge; D là nhóm ablation, loại Exam Anxiety nếu chưa có tại thời điểm dự đoán.
E0 – Shared preprocessing: chọn cột, One-Hot Encoding với reference category, centering và StandardScaler fit trong train/CV. Không loại các biến chỉ vì tương quan biên thấp.
E1 – Polynomial Features (ưu tiên): Hc = H − mean_train(H), Hc² (1 term); Pc = P − mean_train(P), Pc² (1 term tùy chọn). H = Weekly_GenAI_Hours, P = Pre_Semester_GPA. Kiểm tra các thành phần phi tuyến có được giữ lại.
E2 – Interaction Features (ưu tiên): Hc × Use Case dummy (4 terms), Hc × Prompt Skill dummy (2), Use Case dummy × Prompt Skill dummy (8). Giữ main effects trong candidate set; kiểm tra hierarchy sau selection. Lý do: kiểm tra giá trị dự đoán bổ sung và khả năng tạo mô hình thưa.
E3 – Piecewise/Spline Features (optional, mở rộng): max(0, H − k) với knots chọn bằng train CV. Nếu thử E3, sử dụng cùng specification với Ridge/OLS để so sánh công bằng.
Feature selection và L1 + L2 regularization thuộc estimator: đánh giá các encoded terms, không tự động loại cả feature group. Các feature E0–E3 được pipeline tạo tự động.
