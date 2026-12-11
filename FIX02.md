Bản report.md mới đã nâng chất lượng lên rất nhiều so với bản cũ: phần lập luận khoa học, dẫn chứng thống kê (F-test, partial ${R}^{2}$, chẩn đoán phần dư) và trích dẫn sách giáo khoa đều chặt chẽ hơn hẳn.

Tuy nhiên, khi soi kỹ từng số liệu và mạch lập luận dưới góc nhìn người chấm/TA, bản mới vẫn còn **một số mâu thuẫn số liệu khá lộ** và **vài chỗ viết thiếu rõ ràng**. Dưới đây là rà soát chi tiết.

### **1\. Mức độ khắc phục 3 lỗi cũ của TA**

| Lỗi cũ của TA | Mức độ khắc phục | Đánh giá cụ thể |
| :---- | :---- | :---- |
| **1\. Mục tiêu tách rời kết quả & các mô hình không so sánh chung được** | **Đã sửa \~85%** | Đã thống nhất 1 mục tiêu dự đoán chung \+ 2 câu hỏi nghiên cứu (RQ1, RQ2) xuyên suốt từ Mục 1 đến Mục 5; Bảng 4.1 & 4.2 đã chuẩn hóa điều kiện (đều fit trên train, đầy đủ Raw \+ Clipped, hết ô trống). **Còn vướng:** số liệu trả lời RQ1 ở Mục 5 bị lệch với Bảng 4.1, và Mục 6 vẫn nhắc Simple fit trên train+val. |
| **2\. Feature Engineering chọn cảm tính, EDA chưa chứng minh** | **Đã sửa \~85%** | Đã bổ sung bảng sàng lọc 25 cặp tương tác ở Mục 2.4 và nhóm đặc trưng dùng chung E0–E3 ở Mục 2.5. **Còn vướng:** chưa giải thích vì sao vẫn giữ H × K trong mô hình dù nó thậm chí không lọt Top 5 sàng lọc (thua xa Giờ AI × Dependency). |
| **3\. "Nguyên tắc chung" do AI cho, không có sách vở** | **Đã sửa \~95%** | Đã xóa bỏ hoàn toàn ngưỡng 0.1% tự đặt, thay bằng quy tắc **1-SE** trích dẫn chuẩn từ Hastie et al. (2009, §7.10) và James et al. (2021, §6.1.3), kèm kiểm định F lồng nhau và tính phân cấp (§3.3.2). **Còn vướng:** ngưỡng VIF \= 5, 10 chưa gắn nguồn sách và vài chỗ giải thích chọn cấu hình hơi lửng. |

### **2\. Các điểm MÂU THUẪN cần sửa gấp (Dễ bị TA/GV bắt bẻ nhất)**

1. **Mâu thuẫn số liệu nghiêm trọng giữa "OLS thăm dò" (Mục 2.5, 3.1, 3.5, 5\) và Bảng chính (Mục 4.1, 4.3)**  
   * Cùng là **OLS 1 biến Pre\_Semester\_GPA trên tập validation**: Mục 3.1 và Mục 5 (trả lời RQ1) ghi RMSE \= **0.18234** (${R}^{2}=0.864$), nhưng Bảng 4.1 và 4.3 (Simple M03, cũng fit OLS trên train, không clip) lại ghi RMSE \= **0.18687** (${R}^{2}=0.85887$).  
   * Cùng là **Mean baseline trên validation**: Mục 3.1 ghi **0.49518**, nhưng Mục 4.2 ghi **0.497**.  
   * Cùng là **OLS 12 biến gốc (main effects)**: Mục 2.5, 3.5 và Mục 5 ghi RMSE validation \= **0.15711** (${R}^{2}=0.899$), trong khi Bảng 4.3 (OLS I0 không clip) ghi **0.16021** (${R}^{2}=0.89627$) và I0 có clip ghi **0.15773**.  
   * **Hậu quả & Cách sửa:** Người đọc sẽ nghi ngờ "OLS thăm dò" đang dùng một split khác (hoặc có clip/mã hóa khác) so với split chuẩn 70/15/15 ở Mục 4\. Đừng dùng số liệu từ "OLS thăm dò" để kết luận RQ1 ở Mục 5 — hãy dùng đúng số liệu từ **cùng 1 bộ split chuẩn** (Simple M03 \= 0.18687 $\rightarrow$ OLS 4 biến học tập $\rightarrow$ OLS I0 12 biến \= 0.16021 $\rightarrow$ I3 \= 0.15069 $\rightarrow$ Piecewise S6 \= 0.14607) để toàn bộ báo cáo khớp số 100%.  
2. **Mâu thuẫn giữa kết quả sàng lọc tương tác (Mục 2.4) và cấu hình mô hình (Mục 2.5, 3.2, 3.3, 3.6)**  
   * Ở Mục 2.4, bảng sàng lọc 25 cặp cho thấy Giờ AI × Dependency xếp hạng 3 (\$\\Delta\\text{RMSE} \= 0.00053\$), còn Giờ AI × Prompt Skill (H × K) thậm chí **không lọt Top 5** (\$\\Delta\\text{RMSE} \= 0.000013\$ ở Mục 5, nhỏ hơn 40 lần).  
   * Ở Mục 3.3, nhóm cũng tự kết luận H × K *"không có ý nghĩa thực tế"*.  
   * Vậy nhưng trong **tất cả** các mô hình chọn (Ridge 54 term, Interaction I3, Elastic Net EN3), nhóm lại **giữ nguyên H × K** và **bỏ qua Giờ AI × Dependency** mà không thử biến thể bỏ H × K\!  
   * **Cách sửa:** Cần viết rõ một câu lý do biện hộ ngay ở Mục 2.5 hoặc Mục 3.3: *Nhóm vẫn giữ H × K (2 term) không phải vì nó giảm RMSE, mà vì nó là biến trực tiếp kiểm chứng giả thuyết RQ2 (xem độ dốc giờ AI có đổi theo kỹ năng prompt hay không) và để tính đủ bảng độ dốc có điều kiện 5×3 ở Mục 4.4; trong khi Giờ AI × Dependency tạo thêm tới 9 term (do Dependency mã hóa one-hot 9 cột) nhưng chỉ giảm 0.00053 RMSE nên không đáng đánh đổi độ phức tạp*.  
3. **Mâu thuẫn về tập huấn luyện của Simple LR giữa Mục 4 và Mục 6.2**  
   * Mục 4 khẳng định *"Cả 6 mô hình được fit lại trên train (n \= 35,000)"*, nhưng chú thích **Hình 6.5 (Mục 6.2)** lại viết *"Simple không được chấm vì artifact của Simple đã fit trên train \+ validation"*.  
   * **Cách sửa:** Ghi rõ ở Mục 6.4 rằng bảng đánh giá ở Mục 4 dùng bản Simple M03 fit lại trên train để so sánh công bằng, còn ứng dụng web vẫn nạp file .joblib cũ đã fit trên train \+ validation nên trang So sánh trên app ẩn dòng metric của Simple để tránh rò rỉ dữ liệu.  
4. **Thiếu giải thích cho sự khác biệt chuẩn hóa giữa Ridge và Elastic Net & hệ số Dependency \= 10 bị đổi dấu**  
   * Trên cùng ma trận 54 term, **Ridge (Mục 3.2)** chỉ StandardScaler cột liên tục và **giữ nguyên cột 0/1**, còn **Elastic Net (Mục 3.6)** lại StandardScaler **toàn bộ ma trận**. Với phạt L2, giữ nguyên cột 0/1 của nhóm hiếm (Dependency \= 10 chỉ có 138/35,000 mẫu, $std\approx 0.062$) sẽ khiến hệ số của cột hiếm đó chịu mức phạt lớn gấp rất nhiều lần biến liên tục — cần nêu rõ đây là lý do khiến độ dao động của Dependency \= 10 giảm tới 71%.  
   * Ở Mục 4.4, Perceived\_AI\_Dependency \= 10 có hệ số **dương** (\+0.037 gần OLS, \+0.010 Ridge), khác với trực giác thông thường (và đảo dấu so với mô hình không tương tác ở bản cũ). Nên thêm 1 cụm giải thích ngắn (ví dụ: *do đã kiểm soát biến giờ AI và tương tác Direct Answer, cộng với cỡ mẫu hiếm chỉ 138 dòng nên ước lượng không ổn định*).  
5. **Tự mâu thuẫn nhẹ ở Mục 3.6 (Elastic Net) và chưa thống nhất tiêu chí chọn giữa các mô hình**  
   * Ở Mục 3.6, báo cáo viết: *"Quy tắc 1-SE là tiêu chí duy nhất. Cấu hình chọn có paired t-test p \= 0.039 so với cấu hình CV tốt nhất, và trong các cấu hình thỏa 1-SE, BIC thấp nhất là α \= 0.001, l1\_ratio \= 0.5 (-132624, so với \-132588 của cấu hình chọn)."* Câu này đọc xong khiến người chấm tưởng nhóm đang tự chỉ ra mình chọn sai\! Hãy chốt rõ vế lý do: *Tuy nhiên theo tiêu chí 1-SE ưu tiên độ thưa cao nhất (ít hệ số khác 0 nhất), nhóm chọn l1\_ratio \= 1.0 (chỉ giữ 35/54 hệ số, thưa hơn l1\_ratio \= 0.5).*  
   * Ở bảng tổng hợp đầu Mục 3: Interaction, Ridge, Elastic Net dùng **1-SE**, còn **Piecewise** và **Polynomial** lại chọn **RMSE/MSE thấp nhất** (không dùng 1-SE — nếu dùng 1-SE thì Polynomial bậc 3 0.15690 đã nằm trong ngưỡng 1-SE của bậc 4 0.15636). Ngoài ra, Polynomial cũng chọn bậc bằng validation MSE giống Ridge nhưng chỉ có Ridge được cảnh báo *"RMSE validation không còn là ước lượng độc lập"* — cần ghi chú tương tự cho Polynomial và Piecewise.  
   * Ở bảng đầu Mục 3, cột "Trả lời RQ" của **Ridge** ghi *"RQ1: đóng góp của các term AI trên nền 54 term"*, nhưng sang Mục 3.2 và 4.3, Ridge chỉ so sánh Ridge vs OLS trên 54 term và độ ổn định hệ số (không có thí nghiệm ablation tách nhóm AI hay bỏ Anxiety). Nên sửa mô tả cột đó cho đúng thực tế làm trong Mục 3.2.

### **3\. Các vấn đề THIẾU SÓT & VIẾT KHÔNG RÕ (Cho người đọc)**

* **Thiếu định nghĩa nguồn gốc của "25 cặp tương tác" (Mục 2.4):** Bộ dữ liệu có 12 biến gốc ($\binom{12}{2}=66$ cặp có thể tạo ra). Người đọc sẽ thắc mắc tại sao nhóm chỉ thử 25 cặp và 20 cặp không in ra là những cặp nào. Cần nói rõ tiêu chí lọc ra 25 cặp này (ví dụ: tất cả cặp giữa 3 biến liên tục chính H, P, S với các biến định danh/thứ bậc, cộng U × K...).  
* **Thiếu rõ ràng về quy ước dấu phần dư ở Mục 4.5:** Bảng cuối Mục 4.5 ghi nhóm GPA thực tế \= 4.0 có **Độ lệch TB \= \+0.0682**, trong khi đoạn văn phía trên ghi *"bị dự đoán thấp hơn trung bình 0.068"*. Cần mở ngoặc định nghĩa ngay dòng đầu Mục 4.5: **phần dư \= thực tế \- dự đoán ($y-\hat{y}$)** để người đọc hiểu ngay \+0.0682 nghĩa là thực tế cao hơn dự đoán 0.0682 (không bị hiểu ngược là dự đoán vượt 4.0).  
* **Thiếu số liệu và lệch chữ số làm tròn ở Mục 4:**  
  * Mục 4.2 liệt kê số dự đoán vượt 4.0 trên test (Raw) của 4 mô hình nhưng **bỏ sót Interaction I3 và Simple M03** (dù Mục 4.3 có nói Simple M03 vượt 4.0 trên validation).  
  * Lệch chữ số thập phân thứ 5 giữa Mục 4.1 và 4.3: Piecewise S6 Clipped là 0.14486 (Mục 4.1) vs 0.14487 (Mục 4.3); Simple M03 Clipped là 0.18577 (Mục 4.1) vs 0.18576 (Mục 4.3).  
* **Thiếu sót nhỏ về chuẩn học thuật & trình bày:**  
  * **VIF \= 5, 10 (Mục 2.3):** Nên gắn thêm nguồn James et al. (2021, §3.3.3) cho đồng bộ với các thuật ngữ khác đã có nguồn.  
  * **Thiếu công thức toán học:** Cả bài không có công thức cho hàm mất mát của OLS / Ridge / Elastic Net và 4 metric (MAE, MSE, RMSE, ${R}^{2}$). Chèn gọn 1 khung công thức ở đầu Mục 3 và Mục 4 sẽ chuẩn bài báo cáo học máy hơn nhiều.  
  * **Tài liệu tham khảo (Mục 7):** Tài liệu số \[5\] (Amponsah et al., 2026\) bị **thiếu tên bài báo**; toàn bài đang trộn hai kiểu trích dẫn (đánh số 1.–7. ở Mục 7 nhưng trong bài lại trích theo kiểu Author (Year) và chưa trích dẫn \[1\], \[2\], \[7\] trong thân bài).  
  * **Đánh số hình & link chờ:** Mục 2–4 chưa đánh số hình thống nhất như Mục 6 (Hình 6.1 – 6.5); đường dẫn ảnh của Interaction đang trỏ vào folder có timestamp 20261124\_220945\_a68cb6d (nhớ kiểm tra kỹ khi chuyển sang LaTeX); và Mục 6.5 vẫn đang để \*(gắn link sau)\*.

### **Thứ tự ưu tiên chỉnh sửa nhanh trước khi chuyển sang LaTeX**

1. **Ưu tiên 1 (Bắt buộc):** Thống nhất lại toàn bộ con số của "OLS thăm dò" (Mục 2.5, 3.1, 3.5, 5\) về cùng hệ số liệu của split chuẩn Mục 4 (0.18687, 0.16021, 0.49743...) hoặc giải thích tường minh nguồn gốc sự chênh lệch nếu thực sự chạy khác cấu hình.  
2. **Ưu tiên 2 (Bắt buộc):** Thêm 2–3 câu giải thích cho (a) lý do giữ H × K và không chọn H × Dependency, (b) lý do chọn l1\_ratio \= 1.0 ở Elastic Net bất chấp p \= 0.039/BIC, và (c) phân biệt artifact app của Simple LR với bản chấm điểm ở Mục 4\.  
3. **Ưu tiên 3 (Hoàn thiện):** Định nghĩa rõ dấu phần dư $y-\hat{y}$ ở Mục 4.5, bổ sung tiêu chí chọn 25 cặp ở Mục 2.4, điền nốt số vượt 4.0 của Interaction & Simple ở Mục 4.2, sửa lệch số thập phân thứ 5, bổ sung tên bài báo \[5\] và gắn link video demo ở Mục 6.5.

