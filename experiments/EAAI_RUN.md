# Chạy lại kết quả cho EAAI

Mở terminal tại thư mục influence-mad. Các lệnh dùng môi trường ../.venv như các lần chạy Ollama trước.

## 1. Tái phân tích 8.420 debate từ log có sẵn

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

../.venv/bin/python -m experiments.e37_eaai_suite \
  --policy archive --out results/tables/e37_archive_full.json

../.venv/bin/python -m experiments.e37_eaai_suite \
  --policy strict-options --out results/tables/e37_strict_options_full.json
~~~

Hai lệnh chỉ đọc log của bảy benchmark và năm ensemble. Lệnh đầu tái lập quy ước chấm của bản thảo. Lệnh sau kiểm tra câu trắc nghiệm với quy tắc chặt hơn. Parser chấp nhận nhãn hợp lệ đứng riêng hoặc nhãn đi kèm đúng nội dung của phương án. Các phản hồi còn lại là lượt thiếu. Mỗi so sánh bên trong một báo cáo dùng chung scoring và tập candidate.

JSON có matched-support table, hồi quy pooled và fixed effects theo câu hỏi, benchmark và ensemble, kiểm soát slot, horizon và số phiếu vòng cuối, phân tách origin/adoption, CI theo cụm câu hỏi, replay 2×2, và BH-FDR trên 35 ô cho hai phép đối chiếu với history support và final plurality. Comparator mới tổng hợp phiếu theo vòng với trọng số năng lực ước lượng từ training. Có ba thiết kế holdout theo benchmark, theo câu hỏi và đồng thời theo roster lẫn câu hỏi. Dùng --scheme diagnostics để chỉ chạy thống kê và replay 2×2, hoặc --scheme leave_ensemble_and_question_out để chạy riêng holdout cuối. Mỗi khối đã xong được ghi vào JSON. Khi chạy lại toàn bộ, lệnh tính lại các khối từ đầu.

~~~bash
../.venv/bin/python -m scripts.plot_eaai_results \
  --diagnostics results/tables/e37_archive_full.json \
  --ranking results/tables/e37_archive_full.json
~~~

Lệnh vẽ năm hình kết quả PNG và PDF trong figures/. Dùng cùng quy ước chấm cho hình và kết quả trong bài.
Các báo cáo đã tạo nằm trong results/tables/e37_*.json. Để vẽ lại từ số sẵn có, truyền
results/tables/e37_archive_diagnostics.json vào --diagnostics và
results/tables/e37_archive_benchmark.json vào --ranking,
results/tables/e37_archive_question.json vào --question và
results/tables/e37_archive_joint.json vào --joint. Một báo cáo có đủ ba split có thể dùng riêng với --ranking.

## 2. Pilot RE1 trên RCAEval

RE1 có 375 ca metrics từ Online Boutique, Sock Shop và Train Ticket. Pilot dùng 45 ca, gồm ba nhóm sự cố trên mỗi hệ thống và năm lần lặp trong mỗi nhóm. 330 ca còn lại được giữ riêng theo nhóm hệ thống, dịch vụ và loại sự cố. Pilot dùng để kiểm tra parser, telemetry và chi phí. [Dữ liệu RCAEval](https://huggingface.co/datasets/phamquiluan/RCAEval)

~~~bash
../.venv/bin/python -m pip install pyarrow huggingface_hub

../.venv/bin/python -m experiments.e38_rcaeval prepare \
  --directory results/rcaeval/re1 --split dev
~~~

Lệnh chuẩn bị tải index và 45 file metrics, cố định phiên bản dataset và lưu cách chia tập. Có thể dùng snapshot Parquet với --local /duong/dan/snapshot. Dev-plan.json chỉ gồm input đã chuẩn hóa. Dev-labels.json và design.json giữ nhãn riêng. Lệnh suy luận chỉ đọc plan.

Nếu Ollama chưa chạy, mở terminal khác và chạy ollama serve. Runner dùng ba tag của ensemble gốc. Kiểm tra bằng ollama list.

~~~bash
../.venv/bin/python -m experiments.e38_rcaeval run \
  --plan results/rcaeval/re1/dev-plan.json \
  --out results/rcaeval/re1/dev-run --timeout 360

../.venv/bin/python -m experiments.e38_rcaeval analyze \
  --plan results/rcaeval/re1/dev-plan.json \
  --labels results/rcaeval/re1/dev-labels.json \
  --run results/rcaeval/re1/dev-run \
  --out results/rcaeval/re1/dev-report.json
~~~

**Chi phí pilot tối đa 675 lượt sinh riêng.** Mỗi ca dùng chung ba câu trả lời vòng đầu. Debate thực hiện thêm sáu lượt revision. Independent sampling thực hiện thêm sáu lượt với seed, backbone, temperature, giới hạn output và chỉ dẫn vai trò tương ứng. Mỗi nhánh tương ứng chín lượt gọi. Số token đầu vào có thể khác do revision có thêm lời nhắn. Runner lưu sau từng lượt trả lời thành công và dừng sau ba ca lỗi trong một lần chạy. Có thể Ctrl+C rồi chạy lại đúng lệnh để tiếp tục.

Agent chỉ nhận bí danh dịch vụ và tóm tắt thay đổi telemetry trong cửa sổ 120 giây trước và sau mốc benchmark. Thí nghiệm đo khả năng định vị nguyên nhân khi đã biết thời điểm xảy ra sự cố. Baseline RCA xếp hạng dịch vụ theo thay đổi median chuẩn hóa lớn nhất trên các metric đủ dữ liệu. Báo cáo có Top-1, Top-3, recall, extinction, matched concordance, CI theo cụm sự cố và chi phí. Mục reasoning_to_rca_transfer huấn luyện selector hoàn toàn trên archive suy luận rồi chấm trên RCAEval.

## 3. Tập đánh giá riêng sau pilot

Nếu tiếp tục sau khi xem pilot, dùng lại cùng thiết kế đã lưu. Bước này có tối đa 4.950 lượt sinh riêng.

~~~bash
../.venv/bin/python -m experiments.e38_rcaeval prepare \
  --directory results/rcaeval/re1 --split eval

../.venv/bin/python -m experiments.e38_rcaeval run \
  --plan results/rcaeval/re1/eval-plan.json \
  --out results/rcaeval/re1/eval-run --timeout 360

../.venv/bin/python -m experiments.e38_rcaeval analyze \
  --plan results/rcaeval/re1/eval-plan.json \
  --labels results/rcaeval/re1/eval-labels.json \
  --run results/rcaeval/re1/eval-run \
  --dev-directory results/rcaeval/re1 --dev-run results/rcaeval/re1/dev-run \
  --out results/rcaeval/re1/eval-report.json
~~~

Báo cáo cuối trả riêng một kết quả transfer từ bộ suy luận và một kết quả fit bằng 45 ca development. Nếu dùng strict scoring ở nguồn, thêm --source-policy strict-options. Các ca không khôi phục được đáp án vẫn nằm trong mẫu số. Báo cáo so sánh VORSA với competence-weighted trajectory, trajectory logistic, trajectory boosting, final plurality, history frequency, independent sampling và baseline telemetry. Cần kết quả trên tập đánh giá trước khi ghi engineering validation vào Abstract và Contributions.

## 4. Kiểm tra cùng shortlist telemetry trên pilot

Replay dùng 45 transcript có sẵn. Mỗi ca lấy tối đa ba dịch vụ đầu theo baseline telemetry. Các
readout có thể đổi thứ tự giữa những dịch vụ trong shortlist đã được agent đề xuất. Vị trí của
dịch vụ không có vote được giữ theo thứ tự telemetry. VORSA và các classifier được fit trên archive
suy luận. Replay đo tác động của readout sau debate và dùng 0 lượt Ollama mới.

~~~bash
../.venv/bin/python -m experiments.e39_rcaeval_shortlist replay \
  --plan results/rcaeval/re1/dev-plan.json \
  --labels results/rcaeval/re1/dev-labels.json \
  --run results/rcaeval/re1/dev-run \
  --out results/rcaeval/re1/dev-shortlist-replay.json
~~~

Trên pilot này, shortlist chứa đáp án đúng của 44/45 ca. Telemetry đứng đầu đúng 41/45 ca.
Trajectories chỉ có từ hai ứng viên trong shortlist ở 10 ca. VORSA đứng đầu đúng 37/45 ca. Nó làm
sai bốn lựa chọn đúng của telemetry và không sửa được ca nào. Đây là kết quả development trên
log của prompt cũ.

Nếu cần đo tác động của việc cho agent thấy shortlist từ đầu, dùng plan riêng dưới đây. Các
agent nhận cùng tập ứng viên, theo thứ tự bí danh và không thấy thứ hạng telemetry. Phép thử
này phát sinh tối đa 675 lượt mới, dùng cùng 45 ca development.

~~~bash
../.venv/bin/python -m experiments.e39_rcaeval_shortlist prepare \
  --plan results/rcaeval/re1/dev-plan.json \
  --labels results/rcaeval/re1/dev-labels.json \
  --out results/rcaeval/re1/shortlist-dev

../.venv/bin/python -m experiments.e38_rcaeval run \
  --plan results/rcaeval/re1/shortlist-dev/plan.json \
  --out results/rcaeval/re1/shortlist-dev/run --timeout 360

../.venv/bin/python -m experiments.e39_rcaeval_shortlist replay \
  --plan results/rcaeval/re1/shortlist-dev/plan.json \
  --labels results/rcaeval/re1/shortlist-dev/labels.json \
  --run results/rcaeval/re1/shortlist-dev/run \
  --out results/rcaeval/re1/shortlist-dev/report.json
~~~

## 5. So sánh cùng 45 ca với telemetry bỏ clipping

Giữ nguyên shortlist đã cho agent xem ở phần 4, thứ tự và bí danh dịch vụ, metric được hiển thị,
prompt, các seed, model, temperature và giới hạn output. Chỉ bỏ giới hạn ±25 của độ lớn các
giá trị trước khi hiển thị. Số token đầu vào có thể thay đổi do số có thêm chữ số và do các lượt
revision đọc câu trả lời mới. Các log cũ và log mới dùng thư mục riêng.

Plan đã được chuẩn bị từ 45 file Parquet trong cache đúng phiên bản. Lệnh prepare dựng lại dữ liệu
đã cắt để kiểm tra từng hàng so với plan gốc, rồi mới xuất plan không cắt. Nếu cần tạo lại:

~~~bash
../.venv/bin/python -m experiments.e40_rcaeval_clipping prepare \
  --directory results/rcaeval/re1 --out results/rcaeval/re1/shortlist-uncapped
~~~

Báo cáo telemetry-comparison.json đo top-1 của baseline trên cùng shortlist, gồm score đầy đủ,
giá trị prompt bị clipping, và giá trị prompt không clipping. Hai phiên bản prompt cùng làm tròn
đến hai chữ số thập phân. Khi đồng hạng, baseline sử dụng thứ tự bí danh đã định trước. Báo cáo
cũng cho kết quả kỳ vọng nếu chia đều xác suất giữa các ứng viên đồng hạng đầu.

~~~bash
../.venv/bin/python -m experiments.e38_rcaeval run \
  --plan results/rcaeval/re1/shortlist-uncapped/plan.json \
  --out results/rcaeval/re1/shortlist-uncapped/run --timeout 360 && \
../.venv/bin/python -m experiments.e39_rcaeval_shortlist replay \
  --plan results/rcaeval/re1/shortlist-uncapped/plan.json \
  --labels results/rcaeval/re1/shortlist-uncapped/labels.json \
  --run results/rcaeval/re1/shortlist-uncapped/run \
  --out results/rcaeval/re1/shortlist-uncapped/report.json && \
../.venv/bin/python -m experiments.e40_rcaeval_clipping compare \
  --directory results/rcaeval/re1 \
  --paired results/rcaeval/re1/shortlist-uncapped \
  --out results/rcaeval/re1/shortlist-uncapped/paired-report.json
~~~

Lặp lại đúng lệnh để resume nếu Ollama timeout. Pilot cần tối đa 675 lượt sinh mới. Báo cáo
paired-report.json so sánh VORSA và history voting trước/sau clipping trên từng ca, với CI
theo cụm sự cố. Nó cũng đối chiếu hai phương pháp với telemetry đầy đủ. Đây là phân tích
development trên đúng 45 ca cũ.

Kết quả trên 45 ca thuộc 9 nhóm sự cố:

| Phương pháp | Có clipping | Bỏ clipping |
| --- | ---: | ---: |
| Xếp hạng trực tiếp từ giá trị telemetry trong prompt | 26/45 | 41/45 |
| History voting | 36/45 | 32/45 |
| VORSA | 34/45 | 33/45 |

Khi dùng giá trị trong prompt, bỏ clipping giảm số ca đồng hạng đầu từ 30 xuống 0.
VORSA thay đổi −2,22 điểm phần trăm (CI 95% theo cụm [−15,56; +13,33]). Với cùng
telemetry không clipping, VORSA thấp hơn xếp hạng trực tiếp 17,78 điểm phần trăm
(CI 95% [−26,67; −8,89]). Shortlist được giữ cố định và tạo từ telemetry đầy đủ
trong cả hai điều kiện. Pilot này ghi nhận giới hạn của việc xếp hạng lại bằng
VORSA trên thiết lập đó. Chưa chạy 330 ca giữ riêng.

## 6. Contribution 4 trên RCAEval RE2

Module `experiments.e41_rcaeval_multisource` dùng cùng một backbone cho ba agent. Ở vòng 0, mỗi
agent đọc đúng một nguồn. Hai vòng debate tiếp theo giữ bản tóm tắt nguồn riêng và bổ sung
đáp án cùng lập luận của ba agent từ vòng trước. VORSA dùng bộ chấm hiện có, fit trên archive
8.420 debate suy luận theo policy `archive`. Nhãn RE2 chỉ được dùng để đánh giá. So sánh chính
là **VORSA với history voting trên cùng transcript và cùng tập dịch vụ từng được đề xuất**.
Báo cáo còn có ablation bỏ thành phần path evidence của VORSA.

Snapshot RE2 được cố định theo revision. Chọn Online Boutique và Train Ticket, giới hạn ở các
nhóm sự cố có đủ metrics, logs và traces cho cả ba lần lặp. Loại 90 ca Sock Shop thiếu traces
và cả nhóm ba ca Train Ticket có một lần lặp thiếu logs. Còn 177 ca, gồm **45 development
(15 nhóm)** và **132 giữ riêng (44 nhóm)**. Việc chia tập dùng seed cố định và thực hiện theo
nhóm hệ thống, dịch vụ gây lỗi và loại sự cố. Đánh giá ở cấp dịch vụ khi đã biết mốc sự cố.
[Dữ liệu và ghi chú coverage](https://huggingface.co/datasets/phamquiluan/RCAEval)

Prompt dùng bí danh dịch vụ và số liệu tổng hợp trong cửa sổ 120 giây trước và sau sự cố.
Từ logs, chỉ đưa số lượt và số sự kiện mức lỗi, sau khi lọc các mẫu thông báo chèn lỗi đã định
nghĩa trong code. Từ traces, đưa số span, lỗi, tỷ lệ median duration và bí danh caller phổ biến
nếu ghép được parent span. Từ metrics, dùng độ dịch chuyển median chuẩn hóa, bỏ clipping.
Tên file, nhãn, tên dịch vụ gốc và nội dung log không xuất hiện trong prompt. File
`dev-data-audit.json` ghi số hàng ánh xạ được, số cửa sổ thiếu quan sát và coverage của
dịch vụ đúng trong tập ứng viên từ metrics. Nhóm thiếu dữ liệu trong cửa sổ vẫn được tính.

### 6.1. Chuẩn bị và chạy vòng 0

Từ thư mục `influence-mad`, bật Ollama ở terminal riêng nếu cần. Model mặc định là model đã
dùng cho RE1. Dùng `--local /duong/dan/snapshot` nếu đã tải Parquet và `cases.parquet`.

~~~bash
../.venv/bin/python -m experiments.e41_rcaeval_multisource prepare &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource run --stage round0 &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource analyze --stage round0
~~~

135 lượt sinh. Đọc `results/rcaeval/re2/dev-round0-report.json` và `dev-data-audit.json`.
Kiểm tra tỷ lệ đáp án hợp lệ, độ phủ ở từng nguồn, `round0_union_recall` và số ca logs hoặc
traces tìm được dịch vụ đúng khi agent metrics bỏ sót. Union recall đo khả năng đề xuất,
còn `round0_vote_fusion` đo xếp hạng bằng tổng phiếu của ba đề xuất. Baseline
`telemetry_rank_fusion` gộp thứ hạng tín hiệu số từ ba nguồn và dùng 0 lượt LLM.

### 6.2. Debate và đối chứng trên tập development

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

../.venv/bin/python -m experiments.e41_rcaeval_multisource run --stage debate &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource analyze --stage debate
~~~

Nếu đã chạy vòng 0, còn 270 lượt sinh. Runner lưu sau từng lượt gọi. Khi gặp timeout, chạy
lại đúng lệnh; các lượt đã lưu được dùng lại. Có thể thêm `--timeout 600` khi cần.
Nếu tiếp tục so với hai đối chứng cùng số lượt gọi:

~~~bash
../.venv/bin/python -m experiments.e41_rcaeval_multisource run --stage centralized &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource run --stage shared &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource analyze --stage debate --compare centralized shared
~~~

Mỗi đối chứng thêm 405 lượt sinh. `centralized` lấy chín mẫu độc lập từ prompt có cả ba
nguồn. `shared` dùng ba agent và ba vòng debate, mỗi agent đọc cả ba nguồn. Cả hai gộp
phiếu trong lịch sử đầu ra của mình. So sánh khớp số lượt gọi và số token đầu ra tối đa
mỗi lượt. Báo cáo ghi token thực tế và thời gian vì độ dài đầu vào khác nhau.
Report của debate có Top-1, Top-3, extinction, matched-support concordance và chênh lệch
Top-1 theo cặp với CI 95% bootstrap theo nhóm sự cố. Dịch vụ đồng hạng dùng thứ tự bí danh
cố định. Công cụ benchmark chuyên biệt Multi-source BARO cần thêm dữ liệu time series dẫn xuất
và có quy trình riêng trong [RCAEval](https://github.com/phamquiluan/RCAEval#multi-source-rca-benchmark).

### 6.3. Tập giữ riêng sau khi khóa thiết kế

Dùng cùng tham số prepare như tập dev. Tối đa 3.564 lượt sinh cho ba chế độ, mỗi chế độ
1.188 lượt. Các lệnh đánh giá ghép ca theo cùng một plan.

~~~bash
../.venv/bin/python -m experiments.e41_rcaeval_multisource prepare --split eval &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource run --split eval --stage debate &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource run --split eval --stage centralized &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource run --split eval --stage shared &&
../.venv/bin/python -m experiments.e41_rcaeval_multisource analyze --split eval --stage debate --compare centralized shared
~~~

## 7. RCAEval RE2 khi telemetry không đầy đủ

`experiments.e42_rcaeval_incomplete` lưu một thiết kế riêng trong
`results/rcaeval/re2-incomplete`. Dùng cùng split 45 ca development và 132 ca giữ riêng
ở Mục 6. CPU loại khỏi điểm standardized shift các kênh chỉ có mẫu số sàn và kiểm tra
số mẫu trong cả hai cửa sổ. Quy tắc này được chọn sau khi xem pilot complete, nên 45 ca
được dùng để phát triển giao thức. Áp dụng nguyên quy tắc trên holdout.

| Điều kiện | Dữ liệu quan sát được |
| --- | --- |
| `complete` | Cả ba nguồn, cửa sổ 120 giây mỗi phía |
| `missing-metrics` | Bỏ họ CPU của mọi dịch vụ trong cả hai cửa sổ |
| `delayed-metrics` | Đủ 120 giây trước sự cố, chỉ có 30 giây metrics sau sự cố |
| `missing-logs` | Bỏ log của khoảng một phần ba dịch vụ, chọn theo seed và bí danh trước khi chấm |
| `partial-traces` | Giữ trung bình một nửa trace ID bằng hash cố định, giữ nguyên các span quan sát được của mỗi trace được chọn |

Mỗi ca có cùng danh mục dịch vụ và cùng bí danh qua các điều kiện. Baseline số và các
phương pháp LLM nhận cùng telemetry sau khi áp dụng mask. Các agent phân tán nhận
từng nguồn, còn centralized nhận hợp của ba nguồn. Các mô phỏng giữ nguyên mốc sự cố.

### 7.1. Stage A, chỉ dùng CPU

~~~bash
../.venv/bin/python -m experiments.e42_rcaeval_incomplete evidence --offline
~~~

Bỏ `--offline` nếu máy chưa có đủ Parquet trong cache. Báo cáo
`results/rcaeval/re2-incomplete/dev-evidence-report.json` có Top-1 và Top-3 của
từng nguồn, rank fusion, Top-1 oracle của ba nguồn và recall của hợp ba danh sách Top-3.
Hợp này có thể chứa đến chín dịch vụ, nên dùng kết quả rank fusion Top-3 để kiểm tra
cải thiện dưới cùng ngân sách ứng viên. Các chênh lệch đi kèm số ca cứu được, số nhóm
sự cố tương ứng và CI theo cụm nhóm. Oracle và recall của hợp dùng để khảo sát khả
năng bổ sung. Cả hai đều không phải accuracy của một bộ chọn triển khai.

Xem chênh lệch với metrics trên từng điều kiện thiếu. Nếu không có tín hiệu bổ sung
trên nhiều nhóm sự cố, dừng ở Stage A. Nếu tiếp tục, ghi lại điều kiện được chọn từ
development trước khi xem holdout. Chạy lại Stage A với `--split eval` khi muốn
đánh giá giao thức đã khóa trên 132 ca giữ riêng. Lệnh eval có thể cần tải thêm Parquet.

Kết quả development trên 45 ca cho thấy `delayed-metrics` là điều kiện duy nhất có
thêm ứng viên đúng ngoài Top-3 của metrics. Metrics đạt 24/45 Top-1 và 33/45 Top-3.
Hợp ba danh sách Top-3 đạt 39/45, thêm sáu ca trên ba nhóm sự cố. Rank fusion với
cùng giới hạn ba ứng viên đạt 31/45. Oracle chọn giữa ba đáp án Top-1 đạt 29/45.
Đây là tín hiệu để thử vòng 0 của LLM trong điều kiện metrics đến trễ. Chênh lệch
recall của hợp có CI 95% từ 0 đến 31,1 điểm phần trăm trên tập development.

### 7.2. Stage B, chạy các lần suy luận trên một điều kiện

Ví dụ dưới đây dùng `delayed-metrics`, điều kiện được chọn từ kết quả development.

Vòng 0 đã hoàn tất trên 45 ca và đọc được cả 135 phản hồi. Agent metrics đúng
21 ca. Logs và traces bổ sung ba ca từ hai nhóm sự cố, đưa độ phủ hợp ba đề xuất
lên 24/45. So với Top-3 của baseline metrics, hợp ba đề xuất bổ sung ba ca nhưng
bỏ sót 12 ca mà baseline có trong Top-3 (24/45 so với 33/45). Gộp phiếu vòng 0
đạt 7/45 Top-1, so với 24/45 của baseline metrics. Kết quả development này chưa
cho thấy cơ sở đủ mạnh để mở rộng debate hoặc chạy tập giữ riêng.

~~~bash
re2_condition=delayed-metrics
../.venv/bin/python -m experiments.e42_rcaeval_incomplete run --condition "$re2_condition" --stage round0 &&
../.venv/bin/python -m experiments.e42_rcaeval_incomplete analyze --condition "$re2_condition" --stage round0
~~~

Nếu các ứng viên vòng 0 có đủ bổ sung, chạy các đối chứng và debate.

~~~bash
../.venv/bin/python -m experiments.e42_rcaeval_incomplete run --condition "$re2_condition" --stage debate &&
../.venv/bin/python -m experiments.e42_rcaeval_incomplete run --condition "$re2_condition" --stage independent &&
../.venv/bin/python -m experiments.e42_rcaeval_incomplete run --condition "$re2_condition" --stage centralized
~~~

Distributed debate và independent sampling dùng chung vòng 0. Ở vòng tiếp theo,
independent sampling tiếp tục dùng nguồn riêng với seed theo lượt mà không đọc phản
hồi trước. Centralized là chín mẫu độc lập, mỗi mẫu đọc cả ba nguồn. Cả ba dùng chín
lượt gọi tính cả vòng 0. Báo cáo ghi token và thời gian thực tế. Có thể chạy thêm
`--stage shared` cho đối chứng debate mà mỗi agent đọc cả ba nguồn. Runner lưu sau
từng câu trả lời và có thể resume bằng cùng lệnh.

### 7.3. Stage C, chấm VORSA và baseline

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../.venv/bin/python -m experiments.e42_rcaeval_incomplete analyze --condition "$re2_condition" \
  --stage debate --compare independent centralized
~~~

Kết quả có majority vòng cuối, history voting, trajectory logistic, trajectory boosting
và VORSA trên cùng transcript, cùng một tập ứng viên cho các bộ chọn dùng lịch sử.
VORSA và hai baseline học trajectory dùng archive suy luận có sẵn để fit. Phân tích báo
cáo Top-1, Top-3, history candidate recall, final candidate recall, extinction và
matched-support concordance. Chênh lệch Top-1 dùng CI ghép cặp theo nhóm sự cố.
Để kiểm tra trên nhóm giữ riêng, thay `--split eval` ở mỗi lệnh sau khi đã chuẩn bị
plan eval và khóa điều kiện từ development. Parser vòng 0 mới dùng câu trả lời có nhãn
ở dòng đầu và chấp nhận một bí danh được nêu rõ khi model đổi định dạng. Các phản hồi
mâu thuẫn được giữ là lượt thiếu.

## 8. RE2 metrics đến trễ, xếp lại shortlist cố định

`experiments.e43_rcaeval_shortlist_rerank` dùng lại plan và số liệu đã xử lý ở
`re2-incomplete/delayed-metrics`. Lệnh prepare tách riêng tối đa ba dịch vụ dẫn đầu
theo điểm metrics và lưu run mới tại `re2-incomplete/delayed-metrics-top3`.
Danh sách lựa chọn trong prompt xếp theo bí danh, còn thứ tự gốc của metrics được
giữ riêng để chấm và để xử lý ứng viên chưa có phiếu. Prompt giữ toàn bộ bối cảnh
telemetry của nguồn được cấp, bao gồm triệu chứng ở các dịch vụ ngoài shortlist.

Development có 45 ca. Baseline metrics đúng 24 ca ở Top-1 và shortlist chứa nguyên
nhân đúng ở 33 ca. Cả 45 ca đều được tính khi chấm; 12 ca thiếu dịch vụ đúng giới
hạn Top-1 tối đa của mọi phương pháp trên shortlist này ở 33/45.

### 8.1. Chạy thử trước khi gọi thêm debate

~~~bash
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank prepare &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank run --stage centralized_once &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank run --stage round0 &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank analyze   --stage round0 --compare centralized_once
~~~

Centralized một mẫu tốn 45 lượt và distributed vòng 0 tốn 135 lượt mới vì prompt
đã có shortlist. So số ca sửa được và số ca làm sai thêm so với metrics trong
`dev-round0-report.json`. Báo cáo còn ghi tỷ lệ ứng viên đúng được agent đề xuất
trước khi chèn lại các ứng viên giữ nguyên từ metrics. Runner lưu từng phản hồi
và tiếp tục được khi chạy lại cùng lệnh.

Kết quả development: cả centralized một mẫu và gộp phiếu vòng 0 đạt 17/45 Top-1,
thấp hơn metrics (24/45). Centralized sửa hai ca và làm sai thêm chín ca. Gộp
phiếu vòng 0 sửa không ca nào và làm sai thêm bảy ca. Trong ba ca metrics xếp sai
mà vòng 0 có agent đề xuất đúng, cả ba đều thiếu phiếu cho ứng viên metrics xếp đầu,
nên quy tắc giữ vị trí không có phiếu chưa thể sửa các ca đó ở vòng 0. Dừng pilot
xếp lại shortlist ở đây; kết quả này chưa đo VORSA sau debate.

### 8.2. Debate và đối chứng

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank run --stage debate &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank analyze   --stage debate --compare centralized_once
~~~

Debate chỉ thêm 270 lượt nếu đã có vòng 0. So chính là chênh lệch Top-1 của VORSA
so với history voting và thứ tự metrics. Report cũng có final plurality, trajectory
logistic và trajectory boosting. Với các bộ chọn dựa trên phiếu hoặc đường đi,
chỉ hoán đổi các vị trí có ứng viên đã nhận được phiếu hoặc điểm. Các vị trí còn
lại giữ nguyên theo thứ tự metrics. Quy tắc này giữ cùng shortlist và cắt bớt nguy
cơ sửa một quyết định dựa trên các ứng viên chưa được agent xem xét trong phản hồi.
Centralized một mẫu chọn dịch vụ được nêu rõ làm Top-1, hoặc dùng thứ tự metrics
nếu phản hồi không hợp lệ. Kiểm tra chất lượng riêng với đối chứng chín mẫu cùng
ngân sách lượt gọi khi cần:

~~~bash
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank run --stage independent &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank run --stage centralized &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank analyze   --stage debate --compare centralized_once independent centralized
~~~

Independent dùng lại vòng 0. Centralized chín mẫu dùng lại mẫu đầu. Để chạy holdout,
tạo plan gốc bằng `experiments.e42_rcaeval_incomplete evidence --split eval` rồi
thêm `--split eval` vào mỗi lệnh trên, với giao thức đã khóa từ development.

## 9. Pilot định vị file trên SWE-bench Lite

`experiments.e44_swe_file_localization` chạy CPU, chưa chạy debate hoặc VORSA.
Lấy 12 issue mỗi repository Matplotlib và SymPy cho development bằng seed cố định.
Scikit-learn được giữ riêng ở cấp repository, 12 issue, để kiểm tra retrieval sau
khi chọn thiết kế. Đầu vào là nội dung issue và các file Python trong package ở
commit gốc. Loại file test khỏi danh mục ứng viên. Mã đọc archive dưới dạng dữ liệu
và phân tích cú pháp AST, không chạy mã nguồn từ snapshot. Gold là các file Python
trong danh mục trước sửa mà bản vá của maintainer sửa hoặc xóa. Issue không có file
gold đủ điều kiện được liệt kê riêng và không tính vào mẫu định vị file hiện có.

Ba cách tạo ứng viên là BM25 trên nội dung file và đường dẫn, BM25 trên tên file,
class và hàm, và các file kề trong đồ thị import một bước từ Top-5 BM25. Đánh giá
từng cách và reciprocal rank fusion trên cùng ngân sách năm file. Hợp các danh sách
Top-5 chỉ dùng để khảo sát tín hiệu bổ sung, vì hợp có thể chứa hơn năm file.
[Phạm vi SWE-bench Lite](https://www.swebench.com/lite)

~~~bash
../.venv/bin/python -m experiments.e44_swe_file_localization --download \
  --index /tmp/eaai-swe-lite.parquet --snapshots /tmp/eaai-swe-snapshots \
  --out results/tables/e44_swe_lite_dev.json --jobs 4
~~~

Cache dùng lại các snapshot đã tải. Dùng `--split eval` và đổi file đầu ra để chạy
Scikit-learn. Chỉ số gồm Hit@1, Hit@5, macro Recall@5, và danh sách issue mà rank fusion
sửa được hoặc làm sai thêm so với BM25.

Trong 24 issue development, 21 có ít nhất một file Python phù hợp trong package
trước sửa. Cả 12 issue Scikit-learn đều đủ điều kiện. Theo thứ tự development và
Scikit-learn, Hit@5 là 11/21 và 8/12 cho BM25 nội dung, 12/21 và 10/12 cho tìm theo
đường dẫn và tên khai báo, 1/21 và 0/12 cho import lân cận, 10/21 và 9/12 cho rank
fusion. Hợp ba danh sách tìm thêm ba issue development so với baseline ký hiệu
và không thêm issue nào trên repository giữ riêng. Pilot chưa tạo transcript
debate và chưa đánh giá VORSA.

### 9.1. Xếp hạng lại Top-5 file trên cùng shortlist

`experiments.e45_swe_shortlist_pier` dùng Top-5 của baseline tìm theo đường dẫn
và tên khai báo đã tạo ở bước CPU. Mỗi file nhận một bí danh theo seed cố định.
Agent thấy cùng nội dung issue, tên file và một trong ba nguồn chứng cứ tĩnh:
tên khai báo, đoạn mã có từ khớp với issue và quan hệ import. Centralized đọc cả
ba nguồn. Kết quả dùng file trong bản vá của maintainer để chấm sau khi inference.
Những file đúng bị thiếu khỏi shortlist vẫn được tính là miss. Lượt trả lời chỉ
hợp lệ khi tên file được chọn thuộc shortlist. Các file có phiếu hoặc điểm được
xếp lên trước cho mọi bộ chọn; các file còn lại giữ thứ tự retrieval để hoàn tất
danh sách. VORSA, logistic và boosting dùng archive suy luận làm dữ liệu fit.

Pilot chạy 5 issue đủ điều kiện đầu tiên từ mỗi repository development theo thứ
tự lấy mẫu đã khóa. Trên 10 issue đó, baseline tên hàm và file đạt 4/10 Hit@1,
shortlist chứa đúng file ở 7/10. Dùng thư mục phụ để giữ riêng pilot và toàn bộ
21 issue development.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
swe_pilot_dir=results/swe-file-rerank/pilot
../.venv/bin/python -m experiments.e45_swe_shortlist_pier prepare \
  --directory "$swe_pilot_dir" --per-repo 5 &&
../.venv/bin/python -m experiments.e45_swe_shortlist_pier run \
  --directory "$swe_pilot_dir" --stage debate &&
../.venv/bin/python -m experiments.e45_swe_shortlist_pier run \
  --directory "$swe_pilot_dir" --stage centralized_once &&
../.venv/bin/python -m experiments.e45_swe_shortlist_pier analyze \
  --directory "$swe_pilot_dir" --stage debate --compare centralized_once
~~~

Pilot cần 100 lượt gọi. Báo cáo chấm Hit@1, Hit@3, coverage của shortlist, số
ứng viên đúng từng được đề xuất, matched-support nếu có cặp đủ điều kiện và
chênh lệch ghép cặp so với retrieval và history voting. Centralized một lượt là
baseline chi phí thấp. Có thể dùng `--stage centralized` cho chín mẫu đọc cả ba
nguồn và `--stage independent` cho chín mẫu phân tán không debate, rồi thêm các
tên đó vào `--compare`. Để chạy toàn bộ development, bỏ `--directory` và
`--per-repo` ở mọi lệnh. Chỉ chạy tập Scikit-learn với `--split eval` sau khi khóa
giao thức và điều kiện so sánh trên development.

Pilot thực chạy đủ 100 lượt Ollama và đọc được tất cả phản hồi. Trên 10 issue,
retrieval và centralized một mẫu đều đạt 4/10 Hit@1. History voting, final
majority, logistic, boosting và VORSA đều đạt 2/10. History voting và VORSA
đạt 5/10 Hit@3 so với 4/10 của retrieval. Trong bốn issue mà file đúng từng
được đề xuất, hai issue mất file đúng ở vòng cuối. Chỉ có một cặp matched-support.
Đây là kết quả development; chưa chạy reranking trên Scikit-learn.

### 9.2. Audit và probe cho Evidence-Conditioned VORSA

Chạy lại trên transcript đã lưu, không gọi Ollama:

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../.venv/bin/python -m experiments.e46_evidence_conditioned_probe
~~~

Thêm `--audit-only` để kiểm tra shortlist và các vị trí điền lại từ retrieval.
Nếu muốn lưu song song với probe, dùng `--out` để đặt tên file riêng.

**Audit.** Cả hai phương pháp dùng cùng 50 ứng viên từ 10 shortlist. Agent từng
đề xuất 15 ứng viên. 35 ứng viên chưa có phiếu vẫn có trong shortlist. History
voting xếp những file có phiếu trước, rồi điền các file còn lại theo thứ tự
retrieval. Trong năm issue đạt Hit@3, bốn issue có file đúng được đề xuất,
còn một issue đạt Hit@3 nhờ bước điền từ retrieval. Shortlist chứa file đúng
ở 7/10 issue, so với 4/10 Top-1 của retrieval. Một bộ chọn hoàn hảo trên cùng
shortlist có thể thêm tối đa ba lần đúng ở Top-1 trên pilot này.

**Probe.** Chấm trên cả 50 ứng viên, kể cả khi support bằng 0. Engineering evidence
hiện là nghịch đảo thứ hạng retrieval vì báo cáo đã khóa chỉ lưu vị trí. Mô hình
nền dùng thứ hạng, tổng phiếu và số lượt có phản hồi hợp lệ. Tín hiệu đường đi
lấy từ VORSA đã fit trên archive, bằng chênh lệch logit VORSA và logit context-support
của cùng ứng viên. Mỗi fold fit mô hình nền trên một repository, cố định logit nền,
rồi fit một hệ số có regularization cho tín hiệu đường đi trên cùng tập train.
Mọi điểm báo cáo là điểm trên repository còn lại. Khi support bằng 0, quỹ đạo
là duy nhất với mặt nạ quan sát cố định, nên phần đóng góp từ quỹ đạo bằng 0.

Trên hai fold development, retrieval + support đạt 2/10 Hit@1 và 4/10 Hit@3.
Thêm phần đường đi đã chuyển giao vẫn đạt 2/10 Hit@1, còn Hit@3 giảm xuống 2/10.
Candidate log loss tăng từ 0.436 lên 0.457. Hệ số đường đi đổi dấu giữa hai fold.
Mô hình boosting dùng retrieval và toàn bộ trajectory đạt 2/10 Hit@1, 5/10 Hit@3.
Các con số này mô tả một probe nhỏ với năm issue huấn luyện mỗi fold. Chưa có
đánh giá trên transcript Scikit-learn.

**Mô hình đầy đủ nếu có dữ liệu hỗ trợ.** Fit phân phối đường đi theo từng nhãn
với ngữ cảnh kỹ thuật `B,C`. Với mỗi nhãn, lấy log-xác suất quỹ đạo quan sát trừ
log tổng xác suất của mọi quỹ đạo có cùng tổng phiếu `S` và mặt nạ quan sát.
Hiệu giữa hai log-xác suất có điều kiện là phần bổ sung cho logit nền
`logit P(Y=1 | B,S,C)`. Probe hiện tại giữ chain từ archive, nơi chain **chưa**
được điều kiện hóa theo `B`. Bởi vậy hệ số thử nghiệm chỉ đo khả năng chuyển giao
của một tín hiệu đã có. Kết quả pilot chưa tạo đủ cơ sở để fit mô hình đầy đủ
hoặc đưa ra claim phương pháp.

Fusion theo đặc trưng đã có tiền lệ. Các đối chiếu cần giữ là
[FABLE](https://proceedings.mlr.press/v206/zhang23a.html) cho gộp nhãn phụ thuộc vào
đặc trưng từng trường hợp, [LocAgent](https://aclanthology.org/2025.acl-long.426/)
cho định vị lỗi qua đồ thị mã nguồn, và learning-to-rank cho gộp các đặc trưng
retrieval. Phần cần xác minh riêng là giá trị của **quỹ đạo vote theo thời gian**
khi tổng support và tín hiệu kỹ thuật được giữ cố định.

### 9.3. Mô hình Evidence-Conditioned VORSA đầy đủ

`experiments.e47_evidence_conditioned_pier` tái sử dụng bộ đếm quỹ đạo của VORSA.
Vector `B` gồm nghịch đảo thứ hạng của file trong ba danh sách Top-5 đã lưu: tên
và đường dẫn, BM25 nội dung và import. Giá trị bằng 0 nếu nguồn đó không trả file
trong Top-5. Các báo cáo retrieval hiện có lưu thứ hạng, nên mô hình dùng thứ
hạng thay cho độ lớn của điểm truy vấn.

Điểm nền là logit logistic từ `B`, tổng số phiếu `S` và mặt nạ lượt có phản hồi.
Với từng nhãn, mô hình transition nhận thêm `B` cùng độ tin cậy theo slot
tính từ dữ liệu training. Với ứng viên đang chấm, dynamic programming tính
khối xác suất của mọi quỹ đạo cùng tổng phiếu và mặt nạ quan sát. Lấy log-xác
suất quan sát trừ log-khối xác suất này trong từng lớp, rồi trừ hai lớp để tạo
phần provenance bổ sung. Với support bằng 0 hoặc mọi lượt quan sát đều ủng hộ,
chỉ có một quỹ đạo phù hợp nên phần provenance bằng 0. Mọi phương pháp xếp hạng
cùng shortlist, kể cả file không có phiếu.

Các đối chứng gồm retrieval, History voting, VORSA archive, logistic dùng
engineering evidence, logistic dùng evidence và support, boosting dùng
evidence và quỹ đạo, và ablation dùng cùng điểm nền nhưng transition không nhận
`B`. Phân tích không gọi Ollama mới. Mọi bước fit chỉ dùng repository training.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../.venv/bin/python -m experiments.e47_evidence_conditioned_pier
~~~

Lệnh trên chạy leave-one-repository-out trên pilot 10 issue. Conditional VORSA
đạt 4/10 Hit@1 và 7/10 Hit@3. Evidence + support đạt 5/10 và 7/10. Retrieval
đạt 4/10 và 4/10, còn VORSA archive đạt 2/10 và 5/10. So với evidence + support,
candidate log loss tăng từ 0.314 lên 0.340 khi thêm phần quỹ đạo. Matched-support
cả hai cùng đạt 10/10 cặp trên bốn issue; đây là các cặp bằng support, có thể khác
evidence. Một fold không có đường đi dương với số phiếu ở giữa hai cực. Các so
sánh này là kết quả phát triển trên mẫu nhỏ.

**Bổ sung 11 issue còn lại của development.** Plan 21 issue đã có sẵn và 100
phản hồi từ pilot đã được sao chép sang checkpoint sau khi đối chiếu nội dung
từng prompt, model và tham số. Nếu chạy trên bản checkout khác, lệnh reuse dưới
đây có thể chạy nhiều lần.

~~~bash
../.venv/bin/python -m experiments.e45_swe_shortlist_pier reuse-run \
  --from-directory results/swe-file-rerank/pilot &&
../.venv/bin/python -m experiments.e45_swe_shortlist_pier run --stage debate &&
../.venv/bin/python -m experiments.e45_swe_shortlist_pier run --stage centralized_once &&
../.venv/bin/python -m experiments.e45_swe_shortlist_pier analyze \
  --stage debate --compare centralized_once &&
../.venv/bin/python -m experiments.e47_evidence_conditioned_pier \
  --directory results/swe-file-rerank
~~~

Còn 110 lượt Ollama trên development nếu đã có 100 phản hồi của pilot. Sau khi
khóa giao thức, lệnh dưới chạy 12 issue Scikit-learn và fit trên development.
Nếu checkout chưa có plan eval, chạy `experiments.e45_swe_shortlist_pier prepare
--split eval` bằng cùng bộ snapshot đã dùng ở bước e44, sau đó chạy:

~~~bash
../.venv/bin/python -m experiments.e45_swe_shortlist_pier run --split eval --stage debate &&
../.venv/bin/python -m experiments.e45_swe_shortlist_pier run --split eval --stage centralized_once &&
../.venv/bin/python -m experiments.e45_swe_shortlist_pier analyze \
  --split eval --stage debate --compare centralized_once &&
../.venv/bin/python -m experiments.e47_evidence_conditioned_pier \
  --directory results/swe-file-rerank --evaluation eval
~~~

Development đã hoàn tất trên 21 issue theo leave-one-repository-out giữa
Matplotlib và SymPy. Conditional VORSA, evidence + support và evidence-only
đều đạt 5/21 Hit@1 và 11/21 Hit@3. Thứ tự retrieval gốc đạt 7/21 Hit@1 và
8/21 Hit@3. So với evidence + support, conditional VORSA sửa một issue và
làm sai thêm một issue. Candidate log loss tăng từ 0.323 lên 0.363. Cả hai
xếp đúng 11 trong 13 cặp cùng support. Scikit-learn đã có plan, chưa chạy
inference. Phần quỹ đạo có điều kiện chưa cho thấy lợi ích bổ sung.

## 10. Chấm mù thêm cho bản EAAI

Packet đã tạo tại `results/e48_blind_review`. Chỉ gửi hai file
`debates_blinded.csv` và `pairs_blinded.csv` cho người chấm. Giữ riêng
`scoring_key.json` vì chứa nhóm phân tầng và nhãn tự động. Phát mỗi người
một bản sao có tên riêng. Chấm độc lập rồi phân xử bất đồng trước khi tổng hợp.

- Trong `debates_blinded.csv`, điền `history_correct` và `final_correct`
  bằng `yes`, `no` hoặc `unsure`. History bao gồm cả vòng cuối. Dùng
  `yes` khi ít nhất một câu trả lời thực sự nêu đáp án chấp nhận được.
  Dùng `unsure` nếu phản hồi bị cắt hoặc cách viết không cho phép xác định.
  Giữ nguyên câu hỏi, đáp án tham chiếu, mã review và nội dung transcript.
- Trong `pairs_blinded.csv`, điền `a_correct` và `b_correct` theo cùng quy ước.
  Hai ứng viên có cùng số phiếu trong từng vòng theo archive. Các lần xuất hiện
  bị đảo thứ tự trong bảng để reviewer không biết lượt, slot hay nhãn tự động.
  Chấm hai ứng viên riêng biệt, kể cả khi cả hai đúng hoặc cả hai sai.
- Mẫu transcript lấy tối đa hai bản ghi trong mỗi tầng benchmark × ensemble ×
  trạng thái gắn cờ tự động, gồm **139 transcript**. Mẫu cặp lấy tối đa ba cặp
  mỗi benchmark từ cohort 351 cặp của bài, gồm **18 cặp**. Mẫu này có thể lặp
  câu hỏi qua các cấu hình và sẽ không được dùng như các quan sát độc lập.
  Tổng hợp transcript nhân trọng số theo kích thước tầng. Cận thấp và cận cao
  phản ánh cách tính các ca chưa phân xử, không phải khoảng tin cậy lấy mẫu.
  Tổng hợp cặp báo cáo mức đồng thuận với nhãn tự động trong mẫu, không thay
  thế kết quả concordance trên 351 cặp.

~~~bash
../.venv/bin/python -m experiments.e48_blinded_archive_review summarize \
  --debates /duong/dan/debates_adjudicated.csv \
  --pairs /duong/dan/pairs_adjudicated.csv
~~~

Để tái tạo một bộ packet độc lập, dùng `--directory` trước subcommand
`export`. Bộ hiện tại chưa có nhãn người chấm.

## 11. Hiệu chỉnh VORSA cho đội hình mới

`experiments.e49_roster_calibration` phát lại archive cả 8.420 debate, không gọi
Ollama. Chia 700 câu hỏi thành ba fold phân tầng theo benchmark. Mỗi fold và
đội hình, giữ nhóm câu hỏi kiểm tra ngoài toàn bộ dữ liệu fit, kể cả transcript
của những đội hình khác trên cùng câu hỏi. Dữ liệu fit nền dùng các đội hình còn
lại. Sau đó bổ sung 0, 8 hoặc 32 câu hỏi được gán nhãn của đội hình đích. Ngân
sách sau chứa ngân sách trước và phân bổ theo vòng qua các benchmark.
Mọi baseline được fit bằng đúng cùng transcript. Một câu hỏi hiệu chỉnh có thể
có nhiều transcript từ các seed đã lưu.

~~~bash
../.venv/bin/python -m experiments.e49_roster_calibration
~~~

Báo cáo giữ nguyên tập test ở mọi ngân sách. So VORSA với bản chỉ dùng số phiếu
theo vòng, trajectory logistic, trajectory boosting và bản dùng trọng số độ
tin cậy của agent. So sánh chính dùng đúng các cặp có cùng số phiếu ở từng vòng.
Top-1 tính trên toàn bộ debate. CI ghép cặp bootstrap theo câu hỏi và giữ cố
định phép fit. Đây là replay trên archive đã dùng phát triển phương pháp và
cần được phân biệt với một đánh giá độc lập trên câu hỏi mới.

Trên 351 cặp có cùng số phiếu ở từng vòng, VORSA đạt 49.29%, 57.69% và 60.11%
concordance với 0, 8 và 32 câu hiệu chỉnh. Bản chỉ dùng số phiếu theo vòng
đạt 50% vì hòa trên các cặp này. Ở mốc 32 câu, chênh lệch so với bản chỉ dùng
số phiếu là +10.11 điểm phần trăm (95% CI [4.68, 15.61]); Top-1 trên 8.420
debate cũng tăng 1.13 điểm (95% CI [0.55, 1.70]). Trajectory logistic vẫn có
concordance cao hơn theo ước lượng điểm (62.68%), còn trajectory boosting
đạt Top-1 cao hơn theo ước lượng điểm (73.43% so với 73.11%). Dữ liệu hiệu
chỉnh giúp VORSA khai thác vị trí người bỏ phiếu, nhưng phép thử này chưa xác
lập vượt trội so với các baseline học quỹ đạo.

### 11.1. Kiểm tra trên câu hỏi mới đối với archive

`experiments.e50_fresh_roster_calibration` khóa 32 câu hỏi mới, tám câu mỗi
benchmark AQuA, BBH, CommonsenseQA và MMLU. Mã loại câu theo ID và văn bản chuẩn
hóa khi đã xuất hiện trong bất kỳ transcript nào dưới `data/debate_logs`.
Chọn cùng lúc 32 câu hiệu chỉnh có transcript lưu sẵn ở đội hình gốc, tám câu mỗi
benchmark. Cả hai ngân sách 0 và 32 đều dùng chung dữ liệu fit nền từ bốn đội hình
khác. Người chấm tự động đọc đáp án tham chiếu từ file riêng sau khi chạy.

Plan dùng ba agent đội hình gốc với nhiệt độ đã khóa. Prompt mới yêu cầu trả lời
trước và giải thích ngắn, với tối đa 64 token. Dữ liệu hiệu chỉnh gồm những
transcript archive, nên khác biệt prompt và ngân sách giữa calibration và test
là một phần của phép thử. Mỗi câu mới có một debate ba vòng. Runner gom theo
vòng và model để giảm việc nạp lại model, giữ thứ tự phụ thuộc giữa các vòng
và lưu từng phản hồi trước khi gọi lượt tiếp theo.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../.venv/bin/python -m experiments.e50_fresh_roster_calibration prepare &&
../.venv/bin/python -m experiments.e50_fresh_roster_calibration run &&
../.venv/bin/python -m experiments.e50_fresh_roster_calibration analyze
~~~

Tối đa 288 lượt Ollama. Chạy lại cùng lệnh nếu gặp timeout. Kết quả trong
`results/e50_fresh_roster/report.json`. So sánh chính là concordance trên các
cặp có cùng số phiếu từng vòng, với trajectory logistic là đối chứng.
Mẫu 32 câu là kiểm tra nhỏ. Nếu không có cặp phù hợp, báo cáo đánh dấu chỉ số
là không ước lượng được, còn Top-1 vẫn tính trên cả 32 câu.

## 12. RCAEval RE2 với ngân sách chuyển ca cho kỹ sư

E51 giữ nguyên chẩn đoán tự động từ metrics trên shortlist Top-3 của E43.
Mỗi chính sách chuyển đúng 20% số ca cho kỹ sư, làm tròn xuống. Chỉ số chính
là số chẩn đoán sai còn lại trên 100 ca. Chuyển ca có nghĩa là đưa ca vào
hàng chờ kiểm tra. Thử nghiệm không đo kết quả xử lý thực tế của kỹ sư.

Các đối chứng dùng khoảng cách giữa hai điểm metrics, tín hiệu telemetry,
và telemetry cộng số phiếu tổng hợp ở từng vòng. Mô hình đề xuất bổ sung
thành phần likelihood của quỹ đạo VORSA đã điều kiện hóa theo tổng phiếu.
Phần VORSA học từ kho benchmark. Các mô hình chọn ca học trên RE2 development,
sau đó được khóa trước khi chấm các nhóm sự cố giữ riêng. So sánh chính là
VORSA với telemetry cộng số phiếu. Các khoảng tin cậy ghép cặp lấy mẫu lại
nhóm sự cố trong từng hệ thống và áp dụng lại ngân sách ở mỗi lượt lấy mẫu.

### Hoàn thành debate development và khóa mô hình

Development đã có vòng 0 trên 45 ca. Runner dùng lại các phản hồi đã lưu và
cần thêm 270 lượt cho hai vòng còn lại nếu cả 45 ca chỉ mới có vòng 0.

~~~bash
cd /Users/trucn/Documents/Project/influence-mad
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank run --stage debate &&
../.venv/bin/python -m experiments.e51_rcaeval_review_triage fit
~~~

### Chuẩn bị và chấm holdout

Thiết kế hiện có 132 ca giữ riêng. Mỗi policy chuyển 26 ca. Debate đầy đủ
cần tối đa 1.188 lượt gọi cho split này. Lệnh evidence dùng snapshot đã khóa
như development. Dùng lại --local hoặc --cache nếu đã chọn ở lần chuẩn bị gốc.
Runner E43 có thể chạy tiếp bằng chính lệnh đã dừng.

~~~bash
../.venv/bin/python -m experiments.e42_rcaeval_incomplete evidence --split eval &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank prepare --split eval &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank run --split eval --stage debate &&
../.venv/bin/python -m experiments.e51_rcaeval_review_triage evaluate
~~~

Các lệnh fit và evaluate chạy CPU trên log có sẵn. Các file được ghi trong
results/rcaeval/re2-incomplete/review-triage/. File frozen.json lưu pipeline
đã khóa và các ID phát triển. File eval-report.json lưu số ca sai bị bỏ sót,
số ca đúng chuyển kiểm tra, tỷ lệ shortlist chứa nguyên nhân đúng và các khoảng
tin cậy ghép cặp. Giá trị dương trong paired_reductions nghĩa là VORSA để lọt ít
chẩn đoán sai hơn đối chứng ở cùng ngân sách.

## 13. Debate có chọn lọc quanh ngưỡng review

E52 dùng điểm đã khóa và log của E51. Telemetry xếp hạng toàn bộ ca trước.
Mỗi phương pháp vẫn chuyển một phần năm số ca cho kỹ sư, làm tròn xuống.
Hai phương pháp có chọn lọc chỉ dùng kết quả debate cho một phần ba số ca
gần ranh giới review nhất. Các ca còn lại dùng điểm telemetry. Quy tắc
một phần ba cố định và không được tối ưu theo nhãn của holdout.

~~~bash
cd /Users/trucn/Documents/Project/influence-mad
../.venv/bin/python -m experiments.e52_rcaeval_selective_debate
~~~

Lệnh chạy CPU và không gọi Ollama. Báo cáo nằm ở
results/rcaeval/re2-incomplete/review-triage/selective-replay.json.
Với 132 ca, mỗi policy đưa 26 ca vào hàng review. Policy chọn lọc dùng kết quả
debate của 44 ca, tương đương 396 lượt gọi nếu triển khai theo lô. Debate toàn bộ
cần 1.188 lượt. Điểm đối chứng gồm telemetry, debate toàn bộ có và không có VORSA,
debate có chọn lọc với số phiếu, và một tập ca chọn ngẫu nhiên có cùng ngân sách debate.

Chênh lệch dương nghĩa là VORSA chọn lọc để lọt ít lỗi hơn ở cùng ngân sách
review. Bootstrap ghép cặp theo nhóm sự cố trong từng hệ thống, tính lại cả
nhóm cần debate và hàng review trong mỗi mẫu. Kết quả E52 trên 132 ca là replay
thăm dò vì kết quả E51 đã được xem trước khi đặt quy tắc chọn lọc.
