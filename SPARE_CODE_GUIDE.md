# Hướng dẫn code SPARE trên nhánh `prototail_v1` (04/12/2026)

Bản vá này áp lên commit `8fc987f` của nhánh `prototail_v1`. Mọi thứ mới đều nằm sau cờ: **không bật cờ mới thì huấn luyện giống hệt v1**. Điều này đã được kiểm tra bằng cách chạy code cũ và code mới trên cùng dữ liệu giả: loss từng epoch, accuracy và số mẫu pseudo trùng khớp (khi đặt `--kmeans-n-init 1`).

## 0. Áp bản vá và kiểm tra trước khi tốn GPU

```bash
git checkout prototail_v1
git checkout -b spare_dev
git apply spare_dev.patch          # hoặc: git am spare_dev.patch (giữ cả commit message)
python tests/test_spare.py         # 9 test toán SPARE, < 2 giây
python tests/smoke_train_cpu.py    # chạy THẬT train_dual 8 cấu hình trên CPU, ~40 giây
python tests/test_spare_checks.py  # chạy thử tools/spare_checks.py trên dữ liệu giả
```

Dòng cuối của smoke test phải là `ALL SMOKE CONFIGS PASSED`. Smoke test dùng ViT tí hon và ảnh giả nên không cần GPU, CUB hay DINOv2. Nó chạy hết vòng train, test, pseudo-label, dump, checkpoint, rồi kiểm tra các dòng log và file đầu ra phải có.

**Quy tắc khi nhờ AI sửa tiếp:** sau mỗi lần sửa, chạy lại `python tests/smoke_train_cpu.py`. Nếu một cấu hình báo `CRASH` hoặc `PROBLEMS`, log được giữ lại để xem (chạy với `SMOKE_KEEP=1` để giữ cả khi qua).

Cần thêm `tensorboard`, `loguru`, `scikit-learn`, `scipy`, `matplotlib`; repo vốn đã dùng các thư viện này.

## 1. Bản vá gồm những gì

| File | Loại | Nội dung |
|---|---|---|
| `model/bacon.py` | sửa | F1–F4, log debug, chẩn đoán, oracle, nối SPARE (mode 4, birth), cờ mới |
| `model/part_modules.py` | sửa | `PartPrototypeBank` thêm chế độ `sumcount` và `ownership`; ckpt cũ vẫn nạp được |
| `model/spare.py` | mới | toán SPARE + một vòng cửa known theo SPARE (`spare_known_door`) |
| `model/diagnostics.py` | mới | forward eval, đo bị nuốt, dump feature, slim ckpt, oracle T0.8 |
| `model/debug_log.py` | mới | `events.jsonl`, `run_info.json`, NaN guard, timer, ghi JSON an toàn |
| `tools/spare_checks.py` | mới | Đường 1 (DINOv2 đóng băng) + phân tích T0.3–T0.7 trên file feature |
| `tools/part_viz_common.py` | sửa | nạp được checkpoint gọn (slim) |
| `scripts/run_spare_experiments.sh` | mới | lệnh chạy T0.9, T0.8, A0–A3, B1 |
| `tests/test_spare.py`, `tests/smoke_train_cpu.py`, `tests/test_spare_checks.py` | mới | kiểm tra |

## 2. Sửa nền (F1–F4)

**F1 — mẫu pseudo được augment thật** (`--pseudo-reload-aug`)
- Code cũ: `create_pseudo_dataset` lưu sẵn tensor ảnh (1 view đã biến đổi) rồi trả về 2 bản giống hệt. Contrastive trên các mẫu này gần như vô nghĩa, và mỗi mẫu chiếm khoảng 600 KB RAM.
- Code mới: lớp `ReloadPseudoDataset` chỉ lưu `uq_idx` và nhãn pseudo. Khi lấy mẫu, nó đọc ảnh gốc từ dataset unlabeled với transform train, nên có 2 view augment thật.
- Hàm phụ `_build_uq_position_map` ánh xạ `uq_idx` sang vị trí trong ConcatDataset.
- Log kiểm tra: `[F1-PSEUDO] sanity: item0 has 2 views, mean |v0-v1| = ...`. Giá trị phải lớn hơn 0.
- Tự bật khi dùng `--pseudo-mode 4`, `--oracle-reroute` hoặc `--spare-birth`, vì mẫu từ các cửa này không mang tensor ảnh.

**F2 — K-means khi test**
- `--kmeans-n-init` mặc định 10. Code cũ không đặt tham số này, nên với sklearn ≥ 1.4 chỉ chạy 1 init. Muốn tái lập số cũ thì đặt `--kmeans-n-init 1`.
- `--eval-also-cls`: khi eval concat đang bật, chạy thêm K-means trên CLS-only và in `[EVAL-CLS-ONLY]` để so. Dòng này cho thấy phần part thật sự đóng góp bao nhiêu vào số eval.
- Mỗi lần test in thêm `[EVAL-INFO]`: số mẫu, số chiều feature, concat hay CLS, inertia và thời gian K-means.

**F3 — audit nhánh novel**
- Số "Correct" cũ so trực tiếp chỉ số dim novel với nhãn thật, nên không có nghĩa. Dòng này nay đổi tên thành `Raw id match` và có ghi chú.
- Thêm hai số đo:
  - `F3 majority-purity`: mỗi dim novel đã promote có lớp thật nào chiếm đa số, chiếm bao nhiêu phần trăm;
  - `F3 Hungarian 1-1`: ánh xạ một-một giữa dim và lớp thật.
- Dòng `F3 dims` liệt kê các dim có độ thuần dưới 0.7 hoặc có đa số là lớp known.

**F4 — rò rỉ theo nhóm tần suất**
- `F4 selected by known group`, `F4 swallowed novel by U group`.
- `By door`: số mẫu, tỉ lệ đúng, số novel thật và known thật theo từng cửa (`known_m1`, `known_spare`, `novel_km`, `spare_birth`, `oracle`, `oracle_false`).
- Mọi key cũ trong `pseudo_events.json` giữ nguyên, nên các script vẽ cũ vẫn chạy.

**Phát hiện thêm ở mode 1:** dòng `[MODE 1-DBG]` in số lớp có train-acc = 1.0, top 5 lớp và lịch sử lớp đã chọn. Nếu một lớp bị chọn lại, log có cảnh báo. Trên dữ liệu giả, hiện tượng "kẹt ở class 0" đã tái hiện đúng như nghi ngờ.

## 3. Log để debug

`--debug-level`: 0 là chỉ log cũ; 1 là mặc định; 2 thêm thống kê tensor mỗi `print_freq` batch, dùng khi đang săn lỗi.

**File mới trong thư mục log của run**

| File | Khi nào ghi | Dùng để |
|---|---|---|
| `debug/run_info.json` | đầu run | toàn bộ cờ, phiên bản torch/sklearn, git commit + có sửa dở không, GPU |
| `debug/events.jsonl` | liên tục | mỗi dòng 1 sự kiện (epoch, kmeans_eval, swallow_head, spare_round, oracle, dump, nan_guard). Đọc: `pd.read_json(p, lines=True)` |
| `test_history.json` | **sau mỗi lần test** (code cũ chỉ ghi cuối run) | đường cong accuracy + cột bị nuốt |
| `pseudo_events.json` | **sau mỗi vòng pseudo**, kể cả vòng rỗng | audit + log SPARE / oracle mỗi vòng |
| `feats/feats_ep{E}.pt` | các epoch `--dump-feat-epochs` | feature cho phân tích offline |
| `checkpoints/model_slim_ep{E}.pt` | cùng lúc dump, nếu `--save-slim-ckpt` | checkpoint gọn khoảng 65 MB |
| `CRASH.txt` | khi run chết | traceback đầy đủ + epoch chết |

**Dòng log mới (grep theo tag)**

| Tag | Ý nghĩa | Nhìn gì |
|---|---|---|
| `[RUN-INFO]` | git commit, phiên bản | `dirty=True` nghĩa là đang chạy code chưa commit |
| `[GROUPS]` | số lớp Many/Med/Few của known và novel | |
| banner `Base fixes` / `SPARE` / `Diagnostics` | cờ đang bật | kiểm tra trước khi để run chạy qua đêm |
| `[DBG-EPOCH]` | cỡ train set, số mẫu labeled/unlabeled đã thấy, % unlabeled được head đoán vào dim novel, conf trung bình, entropy attention theo slot, số batch NaN | entropy slot gần 1.0 là attention trải đều, slot không bắt được part |
| `[NAN-GUARD]` | loss NaN/Inf: batch, mọi thành phần loss, uq_idx | `--debug-nan-stop` để dừng ngay |
| `[DBG-BANK]` | gate (v1) hoặc Z (ownership) theo nhóm, số lớp có thống kê, độ trôi prototype | trôi lớn ở cuối run là prototype chưa ổn định |
| `[DBG-OWN]` | capacity κ theo số mẫu n_c | đây là dữ liệu cho hình capacity của paper |
| `[DBG-BORN]` | Z ở slot lệch của từng lớp đã sinh | Z < 0.5 nhiều vòng: lớp sinh không tách khỏi cha, nên gộp |
| `[EVAL-INFO]`, `[SWALLOW-KM]` | mỗi lần test: % mẫu novel rơi vào cụm K-means khớp lớp known, tách UMany/UMed/UFew | |
| `[SWALLOW-HEAD]` | (`--diag-swallow`) % novel bị head đoán thành known, theo nhóm; số dim novel được dùng | số đo chính của câu chuyện "bị nuốt" |
| `[EVAL-CLS-ONLY]` | (`--eval-also-cls`) accuracy CLS-only so với concat | |
| `[MODE 1-DBG]` | xem mục 2 | |
| `[SPARE-ROUND n]` | tau, null, số ứng viên / nhận / phủ quyết / chọn | |
| `[SPARE-VETO-GT]` | precision, recall của phủ quyết, tỉ lệ phủ quyết nhầm mẫu known (so với alpha), AUROC của T_max / T_mean / không mượn / baseline confidence, recall theo nhóm U | **dòng quan trọng nhất của tầng A** |
| `[SPARE-CALIB]` | cảnh báo khi phủ quyết nhầm known lớn hơn alpha quá 10 điểm | null từ labeled quá chặt, xem mục 6 |
| `[SPARE-OWN]` | κ trung bình, Z theo nhóm, số mẫu chọn theo nhóm | |
| `[SPARE-BIRTH]`, `[SPARE-BIRTH-GT]` | số nhóm, lý do loại từng nhóm, dim được sinh, độ thuần theo nhãn thật | |
| `[ORACLE-PERFECT/NOISY]` | T0.8: số mẫu bị nuốt bắt được, số cờ sai, số lớp novel chạm tới | |
| `[DUMP]`, `[SLIM-CKPT]` | đường dẫn, dung lượng, thời gian | |
| `[TIMER]` | thời gian từng khối + tổng cuối run | |

Mọi dòng dùng nhãn thật đều chỉ để log. Nhãn thật không đi vào lựa chọn, trừ `--oracle-reroute`, vốn là thí nghiệm có chủ đích.

## 4. Chẩn đoán và Đường 2 (thay cho checkpoint)

- `--diag-swallow`: mỗi lần test, chạy thêm 1 lượt forward trên D_U (khoảng 1.8k ảnh với CUB-LT IR10, vài giây).
- `--dump-feat-epochs 50,100,last`: lưu L, D_U và test. Mỗi split gồm CLS của CL backbone, 3 slot, logit head, nhãn, `uq_idx`. Kèm theo trạng thái bank, nhãn đã promote, lớp đã sinh và cờ chính. Khoảng 55 MB mỗi lần với CUB-LT. Thêm `--dump-attn` nếu cần attention map.
- `--save-slim-ckpt`: chỉ lưu tham số được train (block cuối của 2 backbone), head CE, `part_module`, `part_bank`. Nạp lại bằng `tools/part_viz_common.load_backbone_and_parts`; hàm này tự nhận ckpt gọn và lấy trọng số DINOv2 gốc làm nền. `tools/part_keypoint_hitrate.py --ckpt model_slim_epXX.pt` chạy được luôn.
- `--no-full-ckpt`: không lưu file ckpt khoảng 1 GB. Khi đó báo cáo cuối tự dùng trọng số epoch cuối. **Bỏ cờ này nếu cần `--resume`.**
- `--final-eval-on last|best`: `last` là giao thức "epoch cuối" của plan; `best` là hành vi cũ.
- Nếu run dừng sớm (early stop hoặc hết time budget), code vẫn dump một lần ở epoch dừng.

## 5. SPARE

### Toán (`model/spare.py`)
- Thống kê tổng/đếm theo lớp và slot: S, N. Tâm μ = S/N.
- Phương sai quanh tâm của vector đơn vị: σ² = (1 − ‖μ‖²)·n/(n−1), co về trung bình chung với trọng số (n−1) : k0.
- Anh em s(c) là lớp known gần nhất. Khoảng cách đã trừ nhiễu là g. Trọng số Z = g / (g + σ²/n). Tâm mượn μ̃ = Z·μ_c + (1−Z)·μ_s.
- Phương sai của tâm mượn tính cả độ lệch do mượn: σ² + Z²·noise_c + (1−Z)²·(noise_s + g).
- Điểm của slot: z_m = ‖r_m − μ̃‖² / phương sai trên; z ≈ 1 nếu mẫu thuộc lớp. T = max_m z_m.
- Ngưỡng τ là quantile (1 − α) của T trên mẫu labeled. Mỗi mẫu được chấm với tâm đã bỏ chính nó ra (leave-one-out, chính xác vì thống kê là tổng/đếm). Cách này thay cho cross-fit chẵn/lẻ trong plan và không tốn nửa dữ liệu.
- Gom mẫu bị phủ quyết theo (lớp cha, slot lệch m*, hướng lệch). Một nhóm được giữ khi đủ cả các điều kiện sau:
  - đủ cỡ;
  - các hướng lệch cùng chiều (cos ≥ γ);
  - tâm nhóm nằm ngoài đám mây labeled của lớp cha;
  - độ lệch của tâm nhóm ≥ τ − 1;
  - tồn tại qua đủ số vòng.

### Cờ
| Tầng | Cờ | Mặc định |
|---|---|---|
| A1 | `--proto-update sumcount`, `--sumcount-gamma 0.5` (quên mỗi epoch), `--proto-start-epoch 30` | `ema` |
| A2 | `--ownership` (cần sumcount): trọng số slot = ε + Z, prototype = P̃; bỏ L_gate, L_cap; `--own-k0 5`, `--own-eps 0.1`, `--own-refresh-iters 20` | tắt |
| A3 | `--pseudo-mode 4`: xét mọi lớp known; `--spare-alpha 0.05`, `--spare-tau-inflate 1.0`, `--spare-score max\|mean`, `--spare-cap 30`, `--spare-max-total 600`, `--spare-conf-bar` (mặc định k/C), `--spare-stats-include-pseudo` | — |
| B1 | `--spare-birth`, `--spare-birth-gamma 0.5`, `--spare-birth-min 5`, `--spare-birth-persist 2`, `--spare-max-births 10` | tắt |
| T0.8 | `--oracle-reroute perfect\|noisy`, `--oracle-recall 0.3`, `--oracle-false-frac 0.3`, `--oracle-cap 20` | `off` |

Tổ hợp cờ sai sẽ bị báo lỗi ngay khi khởi động (`check_spare_args`), ví dụ mode 4 mà không có `--use-parts`.

### Chỗ nối trong `bacon.py` (tìm theo tên, số dòng có thể lệch)
- `train_dual(... labeled_eval_loader=None)`: khởi tạo `args.dbg`, chụp nhóm tần suất, tạo bank với chế độ theo cờ.
- Đầu mỗi epoch: decay S, N và `refresh_ownership()`.
- Khối cập nhật prototype (`# --- prototype update`):
  - chế độ `sumcount` chỉ dùng mẫu labeled và mẫu đã promote;
  - bỏ cửa sổ novel conf > 0.7;
  - tính lại Z mỗi `--own-refresh-iters` batch.
- Fused CE: khi bật `--ownership` thì bỏ L_gate, L_cap và không `step` `optimizer_gate` (GradScaler fp16 sẽ báo lỗi nếu step một optimizer không có gradient).
- Khối pseudo:
  - `elif args.pseudo_mode == 4` gọi `spare_known_door`;
  - sau đó chạy oracle (nếu bật), rồi đến cửa novel k-means;
  - audit, cập nhật loader (F1), cập nhật `set_class_counts`;
  - ghi event của vòng.

## 6. Hai phát hiện khi viết và kiểm thử

1. **Ước lượng phương sai cho lớp ít mẫu phải sửa lệch.**
   - Với feature nhiều chiều, phân phối null của T rất hẹp (trong test với d = 64, τ chỉ khoảng 1.3; với d = 768 có thể còn hẹp hơn). Chỉ cần lệch thang vài chục phần trăm là phủ quyết nhầm tăng vọt.
   - Phương sai "plug-in" 1 − ‖μ‖² thấp hơn thật một hệ số (n−1)/n. Với lớp có n = 3, phủ quyết nhầm lên tới 42% trong khi α = 5%.
   - Sau khi sửa lệch và cộng độ lệch do mượn vào phương sai, z trung bình của mọi lớp về khoảng 1.0 và phủ quyết nhầm còn 4–10% (test `test_null_scale_and_calibration`).
   - Đây là chi tiết đáng viết vào paper: ngưỡng hiệu chỉnh đúng cho lớp đuôi.
2. **Confidence của head phải chia nhiệt độ.**
   - Head CE trả cos trong [−1, 1]. Ước tính softmax thẳng trên 200 lớp cho max cỡ 0.01, ngang ngưỡng k/C, nên gần như không còn ứng viên (trên dữ liệu giả 10 lớp, oracle ra 0 ứng viên đúng vì lý do này).
   - SPARE, oracle và `[SWALLOW-HEAD]` dùng softmax(logit/0.1), giống loss CE lúc train.
   - Cần nhớ: mode 3 cũ vẫn dùng softmax không nhiệt độ, nên rất có thể nó hay SKIP vì lý do này.

Rủi ro còn lại cần đo bằng run thật: mẫu labeled đã được backbone "học thuộc", nên null tính từ labeled có thể chặt hơn null trên D_U (tự xác nhận). `[SPARE-VETO-GT]` in thẳng "known false-veto" để so với α; nếu chênh nhiều thì tăng `--spare-tau-inflate`.

## 7. Chạy thí nghiệm

### Đường 1 — không cần train (DINOv2 đóng băng)
```bash
export CUB_ROOT=/duong/dan/CUB_200_2011
python tools/spare_checks.py extract-frozen --dataset-name cub200 --labeled-classes 100 \
    --imb-ratio 10 --out spare_out/frozen_cub_ir10.pt --M 3,8
for K in km3 km8 grid4; do
  python tools/spare_checks.py analyze --feats spare_out/frozen_cub_ir10.pt --part-key $K \
      --out-dir spare_out/frozen_$K
done
```
- Bước extract in tỉ lệ patch tiền cảnh; con số này nên nằm khoảng 0.2–0.6. Nếu lệch thì chỉnh `--fg-thresh`.
- Mỗi thư mục có `report.md` (đọc file này trước), `results.json`, `t03_swallow.png`, `t05_auroc.png`.
- Ở bảng T0.5, ứng viên được lấy theo SS-KMeans vì file đóng băng không có head.

### Đường 2 — train (lệnh trong `scripts/run_spare_experiments.sh`)
```bash
# T0.9: đo lại công bằng, 3 seed mỗi cấu hình
for s in 0 1 2; do
  bash scripts/run_spare_experiments.sh t09_bacon $s
  bash scripts/run_spare_experiments.sh t09_bacon_teacher $s
  bash scripts/run_spare_experiments.sh t09_v1full $s
done
# T0.8: oracle
bash scripts/run_spare_experiments.sh t08_perfect 0
bash scripts/run_spare_experiments.sh t08_noisy 0
# Sau khi T0.9 xong: phân tích bản thật trên feature đã train
python tools/spare_checks.py analyze --feats <log_dir>/feats/feats_ep199.pt --part-key slots \
    --out-dir spare_out/v1full_s0_ep199
# Tầng A / B (1 seed trước)
bash scripts/run_spare_experiments.sh a0 0   # v1 + F1
bash scripts/run_spare_experiments.sh a1 0   # + sumcount
bash scripts/run_spare_experiments.sh a2 0   # + ownership
bash scripts/run_spare_experiments.sh a3 0   # + mode 4
bash scripts/run_spare_experiments.sh b1 0   # + sinh lớp
```
- Kiểm tra lệnh trước khi chạy thật: `DRYRUN=1 bash scripts/run_spare_experiments.sh a3 0` chỉ in lệnh ra.
- `V1_FULL` trong script lấy theo README (Teacher_C3_imb10). Nếu bảng trong paper dùng cấu hình khác thì sửa đúng biến đó.
- Các lệnh dùng `--test-freq 10`, `--final-eval-on last` và `--no-full-ckpt`.

## 8. Những gì đã kiểm chứng và chưa

**Đã kiểm chứng (trên CPU, dữ liệu giả):**
- 11 unit test toán SPARE, bank, `parse_block_index` và luật gộp lớp sinh (`merge_collapsed_born_dims`);
- 8 cấu hình train_dual chạy hết, gồm v1, F1, BaCon không part, oracle perfect/noisy, mode 4 + mean, và SPARE đầy đủ có sinh lớp;
- tools/spare_checks chạy được trên cả file đóng băng lẫn file dump;
- patch áp sạch lên `8fc987f`;
- các test cũ của repo vẫn qua;
- khi tắt cờ mới, huấn luyện trùng khớp code cũ.

**Chưa kiểm chứng:**
- chạy trên GPU thật với DINOv2 và CUB: đường fp16/GradScaler, thời gian và bộ nhớ thật;
- `extract-frozen` với DINOv2 thật (đã chạy với ViT giả).

**Đã hoàn thiện thêm:**
- Đã cài luật gộp lớp sinh ra (`merge_collapsed_born_dims` trong `model/spare.py` + `PartPrototypeBank.merge_child`): nếu `Z_{k,m*} < 0.5` trong 2 vòng liên tiếp thì gộp dim `k` về lớp cha, chuyển nhãn mẫu đã promote và cộng lại thống kê `S, N`, log `[SPARE-MERGE]`.
- Đã sửa `parse_block_index` trong `model/backbone.py` để không nhận nhầm chỉ số lớp trong module con dạng `mlp.2.weight` mà vẫn hỗ trợ `BlockChunk` (`blocks.0.11...`).

**Còn lại:**
- `--resume` không khôi phục mẫu pseudo đã promote; code v1 vốn cũng vậy.

## 9. Đợt 2 (04/12 chiều): sửa theo kết quả đợt chạy đầu

Bối cảnh: xem `claude/ProtoTail_SPARE_ket_qua_thu_nghiem_dau.md` trong project. Tóm tắt:
- v1 không thêm được mẫu pseudo nào;
- head không bao giờ đoán dim novel;
- ngưỡng tính từ mẫu labeled quá chặt vì mẫu labeled đã bị học thuộc;
- lớp sinh ra không thuần;
- oracle T0.8 làm lộ nhãn thật.

Mọi thứ mới đều nằm sau cờ. Khi tắt các cờ mới, huấn luyện trùng khớp nhánh `spare` (đã kiểm tra bằng smoke test).

| Mã | Cờ | Sửa gì | Log để kiểm tra |
|---|---|---|---|
| F5 | `--novel-assign free` | Cửa novel không cần head đã đoán dim novel. Cụm qua cổng size/stab/sil được gán dim cũ nếu trùng thành viên (Jaccard ≥ 0.3), nếu không thì gán dim novel còn trống mà head ít dùng nhất. | `[NOVEL-PSEUDO] ... assign=free ... kept clusters N`; từng dòng `cluster ...: keep:new-dim` / `keep` / `drop:...` |
| F6 | `--mode1-tiebreak rotate` | Mode 1: nhiều lớp cùng acc = 1.0 thì chọn ngẫu nhiên trong các lớp chưa chọn lần nào (code cũ luôn ra lớp 0). | `[MODE 1-ROTATE]` |
| C1 | `--calib-holdout-per-class 1` (`--calib-holdout-min-n 3`) | Giữ ngoài 1 mẫu labeled mỗi lớp có ≥ 3 mẫu, khỏi MỌI loss (CUB-LT IR10: khoảng 60 mẫu). | `[HOLDOUT] calibration split: ...` |
| C2 | `--spare-calib holdout` | τ của mode 4 tính theo kiểu split-conformal trên tập giữ ngoài, thay cho LOO trên mẫu đã train. | `[SPARE-CALIB-HOLDOUT]`: so τ_holdout với τ_loo, kèm FPR của tập giữ ngoài tại τ_loo (chính là mức "học thuộc"). Dòng này in mỗi vòng, kể cả khi vẫn dùng loo. |
| B2 | `--spare-birth-split-size 12` | Nhóm sinh lớp lớn hơn 12 mẫu được tách bằng k-means trên CLS, k = ceil(n/12); mỗi nhóm con ≥ n_min thành 1 lớp. | `[SPARE-BIRTH-SPLIT]`, `split=[...]`, `born dim=... purity=...` |
| O1 | `--oracle-reroute veto` | Detector hoàn hảo cho mode 4: phủ quyết đúng mọi mẫu novel thật, KHÔNG đưa nhãn thật vào train. Đo phần lời nếu detector đúng 100%. | `[ORACLE-VETO]` |
| O2 | `--oracle-reroute purify` | Gom nhóm hoàn hảo: trên đúng tập mẫu SPARE đã giữ để sinh lớp, mỗi nhãn thật thành 1 lớp (qua các vòng vẫn dùng cùng dim; tắt luật gộp). Đo phần lời nếu gom nhóm đúng 100%. | `[SPARE-BIRTH-SPLIT] ... GT purify`, `born dim=... (reused)` |
| O3 | `--oracle-reroute noisy` (sửa) | Mỗi mẫu bị nuốt chỉ được bốc thăm 1 lần, nên recall tích luỹ ≈ `--oracle-recall` (bản cũ tích luỹ lên khoảng 82%). | `[ORACLE-NOISY] ... caught so far=` |

**Quan trọng khi so sánh:** C1 bớt khoảng 60 mẫu labeled. Vì vậy mọi run đợt 2 (kể cả `r2_v1fix`) đều bật `--calib-holdout-per-class 1` để tập labeled giống nhau. Chỉ so run đợt 2 với run đợt 2.

### Run đợt 2 (preset có sẵn trong `kaggle_push.py --spare-preset`, và trong `scripts/run_spare_experiments.sh`)

| Preset | Gồm | Trả lời câu hỏi |
|---|---|---|
| `r2_v1fix` | v1 Full + F1 + F5 + F6 + C1 | Khi hai cửa pseudo thật sự hoạt động, v1 có hơn khi không có pseudo không? So với T0.9 v1 (số mẫu thêm = 0) |
| `r2_a3cal` | `r2_v1fix` + sumcount + ownership + mode 4 + C2 | Ngưỡng hiệu chỉnh đúng thì cửa known theo SPARE nhận được bao nhiêu, đúng bao nhiêu, có lời không |
| `r2_b2` | `r2_a3cal` + sinh lớp có tách nhóm (B2) | Tách nhóm có nâng độ thuần từ 20–37% lên ≥ 0.7 không |
| `t08_veto` | `r2_a3cal` + O1 | Trần của phần "phủ quyết": detector hoàn hảo lời bao nhiêu |
| `t08_purify` | `r2_a3cal` + sinh lớp + O2 | Trần của phần "gom nhóm": độ thuần 100% lời bao nhiêu |

Ví dụ trên Kaggle: `python kaggle_push.py --dataset-name cub --imb-ratio 10 --seed 0 --spare-preset r2_v1fix`.

**Đọc kết quả theo thứ tự:**
1. `r2_v1fix`:
   - `[NOVEL-PSEUDO] kept clusters` > 0;
   - `F3 majority-purity` của `novel_km`;
   - `[SWALLOW-HEAD] novel dims used` > 0.
2. `r2_a3cal`:
   - `[SPARE-CALIB-HOLDOUT]`: τ_holdout lớn hơn τ_loo bao nhiêu lần;
   - `[SPARE-VETO-GT] known false-veto` phải về gần α (5%), chứ không còn 58–100% như đợt đầu.
3. `t08_veto` và `t08_purify` so với `r2_a3cal`: hai con số này cho biết nên đầu tư vào detector hay vào gom nhóm.
