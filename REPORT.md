# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` pretrained COCO. Giữ cùng weight và cấu hình giữa các vòng: 50 epoch, ảnh 640, batch 8, freeze=23, AdamW, seed 19; dùng mã train gốc của lab.
- **Test:** 30 ảnh từ R04, R05, R06; 80 box gồm `car`: 67, `truck`: 6, `pedestrian`: 7. SHA-256: `60b9e0eeed45b7c979d859a8e5140aa5f4c13c93c9f00c8511deada71ddafd45`. Commit chốt test: `b822b31`, trước khi gửi notebook train.
- **Chọn vòng 0:** chạy `al.py init --seed 42`, lấy lần lượt từ các đoạn ghi để tránh tập đầu chỉ gồm một tuyến đường. R01, R02, R03, R07, R08, R09 có 3 ảnh/đoạn; R10 có 2 ảnh, tổng 20 ảnh. Công cụ kiểm khoảng cách ít nhất 3 giây trong từng đoạn. Có 26 box car, 2 truck và 7 pedestrian; giữ cả ảnh không có vật đạt ngưỡng để model học nền.
- **Gán nhãn:** nhãn test và vòng 0 được trợ lý AI gán từ quan sát ảnh, không dùng model tạo nhãn test. Đây là nhãn có hỗ trợ AI, chưa có lượt xác nhận độc lập của người học. Vẫn có thể sai ở vật nhỏ, bị che hoặc vùng tối; kết quả chỉ có ý nghĩa trong giới hạn chất lượng nhãn này.
- **Trường hợp khó:** `d19_007.jpg`, `d19_047.jpg` có rơ-moóc khung lưới nên bỏ rơ-moóc; `d19_037.jpg`, `d19_220.jpg` có pickup nên gán car; `d19_084.jpg` có xe buýt nên bỏ xe buýt. Áp dụng ngưỡng cao 16 px và chỉ gán phần nhìn thấy.
- **Môi trường:** chuyển việc train sang Kaggle GPU T4 theo yêu cầu; không cần CUDA trên laptop. [Notebook Kaggle](https://www.kaggle.com/code/napplee/day19-active-learning-yolo26-pipeline), bản nguồn trong `notebooks/Day19_Kaggle.ipynb`; hướng dẫn tái lập trong `docs/KAGGLE.md`.

## 2. Kết quả từng phase

N/A — notebook baseline + round0 đã được gửi lên Kaggle và đang chờ GPU (QUEUED). Chưa có ZIP kết quả để nhập; chưa có bằng chứng số liệu cho bất kỳ phase nào. Không điền mAP, AP50, precision hay recall khi chưa đo được.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | N/A | N/A | Chưa có danh sách do round0 sinh ra |
| round2 | N/A | N/A | Chưa có danh sách do round1 sinh ra |

Vòng 0 đã lưu 20/20 ảnh. Chưa tự tạo danh sách vòng 1, 2 vì cần đúng đầu ra của vòng trước.

## 4. Phân tích

- **So với baseline COCO:** N/A — đang chờ phép đo baseline và round0. Sau khi có kết quả sẽ so AP50 từng lớp trên cùng test đã khóa, đồng thời đọc precision/recall ở confidence 0,25.
- **Lớp cải thiện nhiều nhất, kém nhất:** N/A — chưa có số liệu. Test chỉ có 6 truck và 7 pedestrian nên một lỗi cũng làm recall của hai lớp này đổi đáng kể.
- **Bỏ sót và nhận nhầm theo ID:** N/A — chưa có `test_predictions.csv`. Chỉ xác định FN/FP sau khi ghép dự đoán với nhãn cùng lớp ở IoU 0,5; không suy ra lỗi từ ảnh chưa có dự đoán.
- **Ảnh active learning khác vòng 0:** N/A cho quan sát thực nghiệm. Về cơ chế, vòng 0 trải đều đoạn ghi bằng seed cố định; vòng sau ưu tiên confidence gần 0,5, lọc ảnh gần thời gian và ảnh giống nhau, tối đa hai ảnh không có dự đoán. Cần kiểm cả vật bị bỏ sót ngoài các pre-label.

## 5. Giới hạn

- Test chỉ có 30 ảnh từ ba đoạn ghi, không đại diện đầy đủ cho ban đêm, mưa hoặc góc camera khác. Nhiều ảnh trong một đoạn có tương quan; không xem chúng là 30 bối cảnh độc lập. Số box giữa các lớp lệch rõ và nhãn AI chưa được người học xác nhận độc lập.
- Chưa đủ bằng chứng để kết luận active learning tốt hơn chọn ngẫu nhiên. Cần một nhánh chọn ngẫu nhiên cùng ngân sách nhãn và lặp lại nhiều seed để so sánh đáng tin cậy hơn.
- **Tiến độ hiện tại:** hoàn thành chốt test, nhãn vòng 0 và notebook Kaggle; chưa hoàn thành train vòng 0, vòng 1, vòng 2. Lý do hiện tại là chờ Kaggle cấp GPU. Nếu có thêm hai giờ: lấy kết quả vòng 0, rà và train vòng 1/2, nhập các ZIP, tạo summary, sao chép model vòng cuối và phân tích lỗi theo ID thực tế.
