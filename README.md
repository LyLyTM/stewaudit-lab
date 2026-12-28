# stewaudit-lab

Census chính xác (exact rational arithmetic) về **kiểm toán bộ phân loại
tải nhận thức EEG**: vì sao độ chính xác trên cửa sổ ngẫu nhiên (random
window split) thổi phồng so với leave-one-subject-out (LOSO), danh tính
subject rò rỉ ra sao, baseline "nghỉ hay làm việc" mạnh tới đâu, đặc
trưng artefact giữ bao nhiêu tín hiệu, và chuẩn hoá theo thống kê
test-set lợi dụng cân bằng lớp thế nào.

Lấy cảm hứng từ arXiv:2612.40910 — *Rest, Identity, or Artefact?
Auditing What EEG Workload Classifiers Learn on STEW* (Zhang,
Kambhampati, Roy, Abdulla, Bu, nộp 24/12/2026). Chỉ abstract được đọc:
điểm STEW trong văn liệu từ mức ngẫu nhiên tới trên 0,99; chuyển từ
random window split sang LOSO làm độ chính xác nghỉ-vs-task giảm 6–17
điểm xuống 0,75–0,78 (bộ phân loại nông); một cửa sổ 2 giây nhận diện
được subject trong 48 người tới 0,96; phân loại tải 3 mức đạt
0,71–0,80 ở random split nhưng dưới LOSO thua baseline chỉ biết
nghỉ/hay-task; đặc trưng dễ artefact (delta/gamma, điện cực trán
ngoài/thái dương) giữ 79–94% phần trên-ngẫu-nhiên còn lại so với
64–65% của theta/alpha vỏ não; chọn kênh lồng nhau (nested) chọn cùng
hai kênh F8/O2 cho mọi subject giữ lại; trôi (drift) trong bản ghi gần
như không phân loại được (tới 0,53); chuẩn hoá từng subject bằng thống
kê test lợi dụng STEW cân bằng đúng 50/50 — test 10% hay 90% task làm
balanced accuracy giảm 5–6 điểm, hiệu chuẩn nghỉ 30 giây không bị ảnh
hưởng. Mô hình, census và mọi con số dưới đây là hình thức hoá riêng
của lab này, **không** tái lập mô hình/số đo của bài báo.

## Mô hình

- **Rò rỉ split**: xác suất siêu hình học một cửa sổ test có cửa sổ
  cùng subject trong train; census toàn bộ 12.870 cách chia nửa/nửa
  của 4 subject × 4 cửa sổ.
- **Danh tính thuần**: bộ phân loại chỉ biết subject, đoán lớp đa số
  của subject đó; census 81 gán tỉ lệ task {1/4, 1/2, 3/4} cho
  4 subject, kể cả tập con cân bằng tổng thể đúng 50/50.
- **Baseline nghỉ-vs-task**: trần độ chính xác 3 mức (nghỉ/thấp/cao)
  của bộ phân loại chỉ biết nghỉ/hay-task; lưới tỉ lệ lớp phần mười.
- **Retention artefact/vỏ não**: mô hình cộng tính đóng góp
  trên-ngẫu-nhiên; retention từng nhóm khi dùng riêng.
- **Chuẩn hoá test-set**: đặc trưng rời rạc nghỉ {0,…,1}, task
  {1,…,2} (bước 1/4); ngưỡng hiệu dụng dịch theo tỉ lệ task π của
  test, so với chuẩn hoá hiệu chuẩn nghỉ.
- **Phân rã thổi phồng, drift, chọn kênh**: acc_random =
  overlap·acc_ghi_nhớ + (1−overlap)·acc_LOSO; đặc trưng trôi tuyến
  tính theo phần tư bản ghi; xác suất chọn kênh lồng nhau trùng nhau
  nếu chọn ngẫu nhiên. Toàn bộ số học `Fraction` exact.

## Phát hiện chính

- **Random split gần như chắc chắn rò danh tính**: 48 subject × 10
  cửa sổ/subject, một cửa sổ test có "họ hàng" cùng subject trong
  train với xác suất ≈99,82%; 100 cửa sổ/subject thì ≈100%. Census
  4×4: trong 12.870 cách chia nửa/nửa chỉ **6** cách sạch subject
  (0,05%), 9.744 cách (75,7%) mọi subject đều xuất hiện cả hai phía —
  LOSO không phải "khắt khe hơn một chút" mà là giao thức khác hẳn.
- **Cân bằng tổng thể không cứu được rò danh tính**: tỉ lệ task từng
  subject lệch {1/4, 3/4} nhưng tổng thể đúng 50/50 (19/81 gán),
  bộ phân loại chỉ-biết-danh-tính vẫn đạt tới **3/4**, trung bình
  25/38 ≈ 65,8% — không cần chút tín hiệu EEG nào. Chỉ khi mọi
  subject đúng 1/2 thì danh tính mới vô dụng (1/2).
- **Baseline nghỉ-vs-task đã rất cao ở bài 3 mức**: tỉ lệ
  (1/2, 1/4, 1/4) cho trần **3/4** chỉ bằng biết nghỉ/hay-task +
  đoán mức tải đa số; trên lưới phần mười, 51/66 bộ tỉ lệ cho trần
  ≥4/5, trung bình 113/132 ≈ 85,6%. Một điểm 3-mức 0,71–0,80 (random
  split, theo abstract) có thể nằm *dưới* trần baseline này — đúng
  cảnh báo của bài báo khi LOSO thua baseline.
- **Retention cộng vượt 100% chứng minh thông tin dùng chung**: mô
  hình cộng tính buộc retention artefact + vỏ não = 1 đúng; abstract
  báo 79–94% và 64–65%, tổng tối thiểu **143/100** — ít nhất 43 điểm
  phần trăm phần trên-ngẫu-nhiên là thông tin hai nhóm *cùng* chứa,
  nên "artefact giữ 79–94%" không đọc được thành "chỉ 6–21% là thật".
- **Chuẩn hoá test-set là đặt cược vào cân bằng lớp**: đặc trưng nhiễu
  rời rạc, balanced accuracy 9/10 tại π=1/2 tụt còn 4/5 tại π=1/10
  và 9/10 (mất 1/10, cùng chiều 5–6 điểm của abstract), 7/10 tại
  π=1; chuẩn hoá hiệu chuẩn nghỉ giữ nguyên 9/10 mọi π. Đặc trưng
  sạch thì là vách đá: hoàn hảo mọi π∈(0,1), sụp 1/2 tại π=1.
- **Thổi phồng phân rã tuyến tính theo overlap**: LOSO 39/50, ghi nhớ
  99/100: overlap 1/2 đã cho random-split 177/200 (thổi 21/200),
  overlap 9/10 cho 969/1000 — vùng điểm >0,99 trong văn liệu cần
  overlap gần trọn + ghi nhớ gần hoàn hảo, không cần tín hiệu tải.
- **Drift và tải đánh đổi nhau**: đặc trưng trôi theo thời gian,
  hiệu ứng nhãn 0 thì sớm/muộn phân loại hoàn hảo (1) còn nhãn 1/2;
  hiệu ứng nhãn 4 thì nhãn hoàn hảo nhưng sớm/muộn còn 3/4. Drift
  đo được chỉ 0,53 (abstract) nghĩa là trục thời gian gần như không
  mang tín hiệu — rò rỉ chính là danh tính, không phải trôi.
- **Chọn kênh ổn định không thể là ngẫu nhiên**: 6 kênh chọn 2, hai
  subject chọn trùng cặp xác suất 1/15, cả 48 subject cùng một cặp
  ≈10⁻⁵⁵ nếu ngẫu nhiên — F8/O2 cho mọi subject giữ lại (abstract)
  là cấu trúc thật của dữ liệu (dù cấu trúc đó có thể là artefact).
- **Số học abstract**: nhận diện subject 0,96 so với ngẫu nhiên 1/48
  là hệ số nâng 1152/25 ≈ 46 lần; LOSO 0,75–0,78 cộng mức giảm 6–17
  điểm hàm ý random-split 0,81–0,95; hiệu chuẩn 30 giây = 15 cửa sổ
  2 giây.

## Chạy

```bash
python3 -m unittest discover -s tests   # 15 test
python3 benchmarks/run_benchmarks.py    # 10 bảng census, ~0,13 giây
```

Thư viện chuẩn thuần, số học `Fraction` exact.

## English summary

Exact rational census of EEG workload-classifier auditing pitfalls,
inspired by arXiv:2612.40910 (abstract only; all numbers are this lab's
own formalisation). Findings: a random window split leaks subject
identity with probability ≈99.82% already at 48 subjects × 10 windows
(only 6 of 12,870 half-splits of 4×4 are subject-clean); an
identity-only classifier reaches 3/4 even when the dataset is
perfectly 50/50 balanced overall; a rest-vs-task-only baseline caps
three-level accuracy at 3/4 for (1/2,1/4,1/4) class proportions and
≥4/5 on 51/66 of a tenths grid; artefact + cortical retention summing
to at least 143/100 in the abstract proves ≥43 points of shared
above-chance information; test-set normalisation loses 1/10 balanced
accuracy at 10%/90% task proportions while rest calibration stays flat;
random-split inflation is linear in subject overlap, reaching
969/1000 at 9/10 overlap with memorisation.
