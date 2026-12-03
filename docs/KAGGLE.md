# Chạy Day 19 trên Kaggle

Notebook: https://www.kaggle.com/code/napplee/day19-active-learning-yolo26-pipeline

Bản local: `notebooks/Day19_Kaggle.ipynb`. Notebook đang để private trên tài khoản Kaggle đã kết nối.

## Cách chạy

1. Mở notebook, bật Internet và GPU T4, chọn **Save Version → Save & Run All**.
2. Notebook lấy đúng bộ ảnh từ commit nguồn `2e0c32371d6d77e12cd475309cb978637b7eb964`, ghi các nhãn đã rà và kiểm SHA-256 của test.
3. Cài đúng Ultralytics `8.4.215`, chạy `tools/train.py` với YOLO26n, 50 epoch, ảnh 640, freeze=23. Không cần cài CUDA trên laptop.
4. Tải `round0_results.zip` ở Output sau khi phiên chạy thành công, rồi nhập bằng:

```powershell
$env:PYTHONUTF8='1'
py -3.12 tools/al.py unpack "$HOME/Downloads/round0_results.zip" --round round0
py -3.12 tools/al.py batch round1
```

5. Rà ảnh vòng 1, sửa box, nhập XML bằng lệnh import của lab. Tạo phiên bản notebook mới từ nhãn hiện tại:

```powershell
py -3.12 tools/make_kaggle_notebook.py round1
```

6. Upload `notebooks/Day19_Kaggle.ipynb` làm phiên bản tiếp theo của cùng notebook, chạy và tải ZIP. Lặp lại cho `round2`.
7. Sau khi nhập kết quả vòng cuối:

```powershell
py -3.12 tools/al.py summary
Copy-Item results/round2/model.pt models/final.pt
py -3.12 tools/al.py check
```

## Tính nhất quán

- Nhãn test được chốt trước khi chạy baseline và không thay đổi theo kết quả.
- Mỗi vòng train lại từ cùng weight COCO với toàn bộ nhãn đã có.
- Mỗi bản notebook nhúng nhãn tương ứng, không phụ thuộc việc push trước lên GitHub.
- ZIP, model từng vòng và dữ liệu trung gian nằm ở máy; repo chỉ theo dõi model cuối.
- Nhãn ban đầu có hỗ trợ AI và được rà trực quan; cần lưu ý sai số nhãn khi phân tích kết quả.
