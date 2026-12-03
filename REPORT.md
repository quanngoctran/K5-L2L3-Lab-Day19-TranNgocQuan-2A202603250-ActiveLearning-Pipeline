# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.


## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), dùng chung cho baseline và cả ba vòng. Cấu hình giữ nguyên: 50 epoch, `imgsz=640`, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh (đoạn ghi R04, R05, R06, mỗi đoạn 10 ảnh). Có 103 box: `car` 78, `truck` 13, `pedestrian` 12. Bốn ảnh không có vật đạt tiêu chí: d19_035, d19_068, d19_139, d19_267.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng `python3 tools/al.py init --seed 42` và giữ nguyên danh sách. Công cụ chia đều theo đoạn ghi nên 20 ảnh phủ đủ 7 đoạn của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh), các ảnh cùng đoạn cách nhau ≥ 3 giây. Lý do: tập train đầu tiên cần nhiều bối cảnh nhất có thể. Lựa chọn này cũng là mốc "đa dạng ngẫu nhiên" để so với cách model chọn ảnh theo độ bất định ở vòng 1–2. Vòng 0 có 46 box: `car` 34, `truck` 7, `pedestrian` 5.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - d19_280 (test): xe lớn bị cắt ở mép trái gán `car`, chỉ một box. Ban đầu tôi vẽ trùng một box `car` và một box `truck`, sau đó bỏ box `truck`.
  - d19_129 (round2): pickup thùng thấp đỗ bên đường gán `car` theo guideline, bỏ box `truck` mà model gợi ý.
  - d19_119 (round1): xe chở khung/giá lưới nhìn từ phía sau gán `truck`, chỉ ôm phần xe chở.
  - Các mảnh xe rất hẹp ở mép ảnh (rộng < 10 px, không nhận ra lớp) thì bỏ, ví dụ box mép phải d19_012 và mép trái d19_237 mà model gợi ý.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.853 | 0.875 | 0.816 | 0.844 | 0.928 | 0.859 | 0.773 |
| round0 | 20 | 0.782 | 0.794 | 0.786 | 0.790 | 0.930 | 0.623 | 0.794 |
| round1 | 35 | 0.790 | 0.821 | 0.845 | 0.833 | 0.934 | 0.649 | 0.787 |
| round2 | 50 | 0.787 | 0.817 | 0.825 | 0.821 | 0.929 | 0.653 | 0.777 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 69 / 1 / 0 / 0 / 3 | **d19_119** (độ bất định 0,94; 6 box): phía trước là xe chở một khung lưới lớn nhìn từ sau, che phần lớn thân xe. Hình dạng này không giống car hay truck điển hình trong 20 ảnh vòng 0, nên confidence quanh 0,5. **d19_177** (0,91): 4 xe, trong đó 2 xe chỉ cao 17–18 px, sát ngưỡng 16 px. **d19_238** (0,91): model đưa ra 10 box ở conf ≥ 0,05 nhưng sau khi soát chỉ còn 5 vật (2 xe gần, 2 xe nhỏ cao 19 px, 1 người đi bộ), tức là có nhiều box yếu, trùng lặp quanh cùng vật. |
| round2 | 15 / 15 | 43 / 0 / 0 / 0 / 8 | **d19_129** (0,93; 12 box ở conf ≥ 0,05): cảnh ngược sáng, dãy xe đỗ chồng nhau, có một pickup thùng thấp nằm đúng ranh giới `car`/`truck`. Model gợi ý cả hai lớp cho cùng một xe. **d19_091** (0,69) và **d19_172** (0,68) có điểm thấp hơn hẳn, cho thấy sau vòng 1 model đã tự tin hơn trên phần lớn pool. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mọi model fine-tune đều có mAP50 thấp hơn baseline (0,782–0,790 so với 0,853). Phần chênh gần như hoàn toàn đến từ `truck`: AP50 giảm từ 0,859 xuống 0,623 ở round0, và chỉ hồi lên 0,653 ở round2. `car` gần như không đổi (0,928 → 0,929–0,934). `pedestrian` tăng nhẹ ở round0 (0,773 → 0,794), rồi giảm dần về 0,777 ở round2. Recall tốt nhất là round1 (0,845 so với 0,816 của baseline).
- **Lớp cải thiện nhiều nhất và lớp kém nhất:** `pedestrian` là lớp duy nhất vượt baseline ở mọi vòng (cao nhất +0,021 ở round0). `truck` kém nhất (−0,206 so với baseline ở round2). Giả thuyết:
  - Tập train cả ba vòng chỉ có **18 box `truck`** (7 + 9 + 2), so với 131 box `car`. Model học lại ranh giới car/truck theo guideline của lab (pickup thường là `car`) từ quá ít ví dụ, nên kéo nhiều truck thật về `car`.
  - Ở round2 có 6/13 box truck test bị dự đoán thành `car`: d19_024, d19_084, d19_184, d19_212, d19_220, d19_272.
  - Vòng 2 chỉ thêm 2 box `truck`, nên active learning gần như không bổ sung được dữ liệu cho đúng lớp yếu nhất.
- **Lỗi theo ID ảnh (round2):**
  - *Bỏ sót:* **d19_253**, người đi bộ ở [259, 147, 266, 165] cao 18 px không được phát hiện. Cả baseline cũng bỏ sót người này. Giả thuyết: vật chỉ vừa qua ngưỡng 16 px, đứng trong nhóm 5 người sát nhau. Tập train chỉ có 10 box `pedestrian`, gần như không có người nhỏ như vậy.
  - *Nhận nhầm khác lớp:* **d19_212**, xe phía trước ở [172, 148, 204, 176] có nhãn test `truck` nhưng bị đoán `car` với conf 0,82. Đây là xe tối màu nhìn từ phía sau, ở ranh giới pickup/truck. Giả thuyết: model đã học quy ước "pickup → car" từ dữ liệu train, nên nhãn test có thể không nhất quán với nhãn train ở chính ca khó này.
  - *Nhận nhầm vật không phải xe:* **d19_267**, ảnh test không có box nào nhưng model đoán `truck` conf 0,78 ở [384, 152, 454, 212]. Đó là dãy thùng rác lớn màu tối bên vỉa hè. Giả thuyết: khối hộp tối, có bánh, đứng sát lề trông giống đuôi xe tải, và tập train không có ví dụ âm loại này.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:**
  - Vòng 0 trung bình 2,3 box/ảnh. Vòng 1 do model chọn có 70 box/15 ảnh (≈ 4,7 box/ảnh), gồm nhiều dãy xe đỗ, xe nhỏ ở xa, cảnh ngược sáng và vật hình dạng lạ (d19_119).
  - Như vậy model chọn đúng những cảnh đông và khó. Đổi lại, nó không ưu tiên lớp hiếm: vòng 1 chỉ có 9 `truck` và 2 `pedestrian`, vòng 2 có 2 `truck` và 3 `pedestrian`.
  - Trong 11 box bị xóa ở vòng 1–2, tôi không thêm box mới nào. Điều này cho thấy pre-label chủ yếu dư (box mảnh ở mép, box trùng) hơn là thiếu. Tuy vậy, nó cũng có thể phản ánh thiên lệch xác nhận khi soát nhãn gợi ý.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:**
  - Ba đoạn ghi test (R04–R06) không xuất hiện trong pool, nên kết quả đo khả năng tổng quát sang cảnh mới. Nhưng nó chỉ đại diện cho ba con đường và điều kiện ánh sáng đó.
  - Số box hiếm rất ít (13 `truck`, 12 `pedestrian`), nên một box đúng hay sai làm recall của lớp đó thay đổi khoảng 8 điểm phần trăm. Chênh lệch 0,003–0,008 mAP50 giữa round0, round1 và round2 nằm trong mức nhiễu, không đủ để kết luận vòng nào tốt hơn. Mỗi vòng chỉ chạy một seed.
  - Khi phân tích lỗi, tôi phát hiện nhãn test của **d19_160** và **d19_272** có một box `car` ở dải sát đáy ảnh (y ≈ 272–300). Đó là nắp capo/táp-lô của xe đang ghi hình, mà guideline yêu cầu bỏ. Vì test đã chốt trước khi train, tôi giữ nguyên và không sửa sau khi thấy kết quả. Hai box này là FN cho mọi model, nên làm recall `car` của mọi phase thấp đi như nhau (khoảng 2/78). So sánh giữa các phase vẫn công bằng, nhưng giá trị tuyệt đối bị kéo xuống nhẹ.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ:**
  - Tôi dừng ở round2, là số vòng bắt buộc. mAP50 đã chững lại (0,790 → 0,787), và lớp yếu nhất (`truck`) gần như không nhận thêm dữ liệu từ cách chọn theo độ bất định.
  - Nếu có thêm hai giờ, tôi sẽ:
    1. Làm vòng 3 với 15 ảnh đã được chọn sẵn trong `selections/round3.txt`.
    2. Soát pre-label kỹ hơn bằng **Ẩn box** để tìm vật bị sót, không chỉ xóa box dư.
    3. Thử một biến thể chọn ảnh ưu tiên lớp hiếm (`truck`, `pedestrian`) như một thí nghiệm riêng, không dùng điểm test để chọn cấu hình.
    4. Chạy lại mỗi vòng với 2–3 seed để ước lượng độ dao động trước khi kết luận về xu hướng mAP.
