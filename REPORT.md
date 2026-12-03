# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` pretrained COCO. Giữ cùng weight và cấu hình giữa các vòng: 50 epoch, ảnh 640, batch 8, freeze=23, AdamW, seed 19; dùng mã train gốc của lab.
- **Test:** 30 ảnh từ R04, R05, R06; 80 box gồm `car`: 67, `truck`: 6, `pedestrian`: 7. SHA-256: `60b9e0eeed45b7c979d859a8e5140aa5f4c13c93c9f00c8511deada71ddafd45`. Commit chốt test: `b822b31`, trước khi gửi notebook train.
- **Chọn vòng 0:** chạy `al.py init --seed 42`, lấy lần lượt từ các đoạn ghi để tránh tập đầu chỉ gồm một tuyến đường. R01, R02, R03, R07, R08, R09 có 3 ảnh/đoạn; R10 có 2 ảnh, tổng 20 ảnh. Công cụ kiểm khoảng cách ít nhất 3 giây trong từng đoạn. Có 26 box car, 2 truck và 7 pedestrian; giữ cả ảnh không có vật đạt ngưỡng để model học nền.
- **Gán nhãn:** nhãn test và vòng 0 được trợ lý AI gán từ quan sát ảnh, không dùng model tạo nhãn test. Đây là nhãn có hỗ trợ AI, chưa có lượt xác nhận độc lập của người học. Vẫn có thể sai ở vật nhỏ, bị che hoặc vùng tối; kết quả chỉ có ý nghĩa trong giới hạn chất lượng nhãn này.
- **Trường hợp khó:** `d19_007.jpg`, `d19_047.jpg` có rơ-moóc khung lưới nên bỏ rơ-moóc; `d19_037.jpg`, `d19_220.jpg` có pickup nên gán car; `d19_084.jpg` có xe buýt nên bỏ xe buýt. Áp dụng ngưỡng cao 16 px và chỉ gán phần nhìn thấy.
- **Môi trường:** chuyển việc train sang Kaggle GPU T4 theo yêu cầu; không cần CUDA trên laptop. [Notebook Kaggle](https://www.kaggle.com/code/napplee/day19-active-learning-yolo26-pipeline), bản nguồn trong `notebooks/Day19_Kaggle.ipynb`; hướng dẫn tái lập trong `docs/KAGGLE.md`.

## 2. Kết quả từng phase

| Phase | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.647 | 0.602 | 0.738 | 0.663 | 0.681 | 0.366 | 0.893 |
| round0 | 20 | 0.761 | 0.726 | 0.762 | 0.744 | 0.711 | 0.806 | 0.765 |
| round1 | 35 | 0.748 | 0.692 | 0.787 | 0.737 | 0.789 | 0.646 | 0.811 |
| round2 | 50 | 0.735 | 0.708 | 0.787 | 0.746 | 0.797 | 0.598 | 0.811 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 62 / 0 / 0 / 0 / 4 | `d19_044.jpg` (0.9226), `d19_243.jpg` (0.9005), `d19_093.jpg` (0.8960): điểm bất định cao theo dự đoán của round0 |
| round2 | 15/15 | 33 / 0 / 0 / 5 / 0 | `d19_120.jpg` (0.9172), `d19_217.jpg` (0.8908), `d19_238.jpg` (0.8029): điểm bất định cao theo dự đoán của round1 |

Round0 đã gán 20/20 ảnh. Round2 đã tạo danh sách và pre-label cho 15 ảnh round3; round3 là tùy chọn nên chưa gán hoặc train.

## 4. Phân tích

- **So với baseline COCO:** mAP50 tăng từ 0.647 lên 0.761 ở round0, rồi giảm nhẹ qua round1 (0.748) và round2 (0.735). Round2 có F1 0.746, cao hơn baseline 0.663; recall tăng từ 0.738 lên 0.788, còn precision tăng từ 0.602 lên 0.708. Mọi phép đo dùng cùng 30 ảnh test đã khóa.
- **Lớp cải thiện nhiều nhất, kém nhất:** Từ baseline đến round2, AP50 truck tăng 0.366 → 0.598, car tăng 0.681 → 0.797, còn pedestrian giảm 0.893 → 0.811. Tuy vậy truck giảm từ 0.806 ở round0 xuống 0.598 ở round2 và có recall 0.5; chỉ có 6 box truck trong test nên số liệu nhạy với từng lỗi.
- **Bỏ sót và nhận nhầm theo ID:** Ở round2, car có 12 FN/21 FP, truck 3 FN/2 FP, pedestrian 2 FN/3 FP (ghép cùng lớp tại IoU 0.5). FN car tập trung ở `d19_280.jpg` (5), `d19_272.jpg` (3), `d19_266.jpg` (2); FN truck ở `d19_070.jpg`, `d19_168.jpg`, `d19_272.jpg`; FN pedestrian ở `d19_253.jpg`, `d19_266.jpg`. FP car cũng tập trung ở `d19_280.jpg` (6), `d19_272.jpg` (5), `d19_170.jpg` (3). Các kết quả này cần được đọc trong giới hạn chất lượng nhãn test đã nêu.
- **Ảnh active learning khác vòng 0:** Vòng 0 trải đều các đoạn ghi bằng seed cố định. Round1 chọn các frame có uncertainty cao như `d19_044.jpg` (0.9226); round2 chọn các frame như `d19_120.jpg` (0.9172). Điểm uncertainty phản ánh độ không chắc chắn của dự đoán, không đảm bảo ảnh có nhiều vật thể; vì vậy đã rà toàn bộ ảnh và thêm 5 box bị pre-label bỏ sót ở round2.

## 5. Giới hạn

- Test chỉ có 30 ảnh từ ba đoạn ghi, không đại diện đầy đủ cho ban đêm, mưa hoặc góc camera khác. Nhiều ảnh trong một đoạn có tương quan; không xem chúng là 30 bối cảnh độc lập. Số box giữa các lớp lệch rõ và nhãn AI chưa được người học xác nhận độc lập.
- Chưa đủ bằng chứng để kết luận active learning tốt hơn chọn ngẫu nhiên. Cần một nhánh chọn ngẫu nhiên cùng ngân sách nhãn và lặp lại nhiều seed để so sánh đáng tin cậy hơn.
- **Tiến độ hiện tại:** baseline và round0–round2 đã train trên Kaggle T4; nhãn, kết quả, summary và `models/final.pt` đã lưu. Final model là checkpoint round2. Round3 chỉ là vòng tùy chọn; selection/pre-label của vòng này đã được giữ lại nhưng chưa train.
