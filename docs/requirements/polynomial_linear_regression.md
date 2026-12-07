Polynomial Linear Regression
1. Cơ sở lựa chọn (Data-driven)
• EDA (T23) cho thấy GPA Change trung bình theo bốn nhóm AI Hours lần lượt là 0,18737; 0,20513; 0,22908; 0,18915. Pearson giữa AI Hours và Post GPA chỉ bằng −0,01914. Xu hướng tăng rồi giảm là cơ sở để kiểm tra quan hệ phi tuyến, dù chưa chứng minh dạng hàm có điều kiện.
• EDA (T35) đã thử thêm centered AI Hours² vào E3: validation RMSE giảm từ 0,157109 xuống 0,156321, hệ số quadratic = −0,000197372. Pairwise VIF giữa H và H² giảm từ 7,8259 xuống 2,3266 sau centering.
• EDA (T18) ghi nhận 3.371/35.000 mẫu train (9,63%) có Post GPA bằng 4,0. Ceiling Effect tạo cơ sở thử thêm Pre GPA², nhưng đa thức không bảo đảm dự đoán nằm trong giới hạn GPA.
Mục tiêu: kiểm tra liệu polynomial basis có cải thiện khả năng biểu diễn quan hệ phi tuyến và giảm sai số so với main-effects OLS.
2. Feature Engineering Groups
Shared raw input: A + B + C + D theo tab Attribute chọn (12 feature gốc). D là nhóm ablation; loại Exam Anxiety nếu chưa có tại thời điểm dự đoán.
E0 – Shared preprocessing: One-Hot Encoding và centering fit trong train/CV. H = Weekly_GenAI_Hours, P = Pre_Semester_GPA.
E1 – Polynomial Features (trọng tâm): Hc = H − mean_train(H); Hc² (1 term, ưu tiên vì EDA T35 đã có validation result). Pc = P − mean_train(P); Pc² (1 term tùy chọn, kiểm tra ceiling effect). Hc³ là 1 term mở rộng nếu bậc 2 không đủ.
Giữ Hc và Pc là main effects khi dùng các bậc cao hơn; không đưa raw H cùng Hc hoặc raw P cùng Pc vào mô hình có intercept. Không tạo polynomial hàng loạt trên dummy variables.
E2 – Interaction và E3 – Piecewise: không dùng trong benchmark Polynomial riêng để tách biệt ảnh hưởng của polynomial. Các feature E được tạo tự động, không phải input UI.

