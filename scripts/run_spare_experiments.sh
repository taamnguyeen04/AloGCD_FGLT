#!/usr/bin/env bash
# Lệnh chạy các thí nghiệm của plan SPARE (CUB-LT IR10). Chạy từ GỐC repo.
# Dùng:  bash scripts/run_spare_experiments.sh <tên> [seed]
#   tên: t09_bacon | t09_bacon_teacher | t09_v1full | t08_perfect | t08_noisy |
#        a0 | a1 | a2 | a3 | b1 | r2_v1fix | r2_a3cal | r2_b2 | t08_veto | t08_purify | smoke
# Ví dụ: bash scripts/run_spare_experiments.sh t09_v1full 0
#
# Ghi chú:
#  * --test-freq 10: test mỗi 10 epoch (K-means 10 init tốn thời gian).
#  * --final-eval-on last: báo cáo trọng số epoch cuối (giao thức của plan).
#  * --no-full-ckpt: không lưu ckpt ~1 GB; thay bằng feature dump + slim ckpt.
#    BỎ cờ này nếu cần --resume (Kaggle/Modal bị ngắt giữa chừng).
#  * V1_FULL dưới đây lấy theo README (Teacher_C3_imb10). Nếu bảng trong paper dùng
#    cấu hình khác (vd có/không --ablate-adaptive-capacity) thì sửa đúng 1 chỗ này.
set -euo pipefail
NAME=${1:?"thiếu tên thí nghiệm"}
SEED=${2:-0}

BASE="--dataset-name cub200 --labeled-classes 100 --imb-ratio 10 --epochs 200 --stop-epoch 200 \
 --batch-size 256 --num-workers 8 --backbone dinov2_vitb14 --est-freq 10 --ce-warmup 1 --alpha 0 \
 --beta 0.5 --warmup-teacher-temp-epochs 50 --vis-freq 0 --early-stop-patience 0 --seed ${SEED} \
 --test-freq 10 --kmeans-n-init 10 --final-eval-on last"
DIAG="--diag-swallow --dump-feat-epochs 50,100,last --save-slim-ckpt --no-full-ckpt"
# --eval-also-cls: thêm K-means CLS-only mỗi lần test (tốn gấp đôi thời gian eval) -> chỉ bật ở T0.9
CLSO="--eval-also-cls"
TEACHER="--use-momentum-teacher --teacher-m0 0.996"
PSEUDO="--enable-pseudo-labeling --pseudo-warmup-epoch 30 --pseudo-update-freq 10 \
 --max-pseudo-iterations 20 --pseudo-top-ratio 0.8 --max-samples-per-class 500"
NOVEL="--enable-novel-pseudo --novel-warmup-epoch 50 --novel-update-freq 10 --max-novel-iterations 6 \
 --novel-max-samples 200 --novel-jaccard-th 0.6 --novel-agree-th 0.7 --novel-min-size 10"
PARTS="--use-parts --num-slots 3"
V1_FULL="${PSEUDO} --pseudo-mode 1 ${NOVEL} ${PARTS} ${TEACHER}"
# đợt 2: cửa novel không cần head (F5), min-size 6, tập giữ ngoài 1 mẫu/lớp cho mọi run
R2="--pseudo-reload-aug --novel-assign free --novel-min-size 6 --calib-holdout-per-class 1"
R2S="--proto-update sumcount --ownership --pseudo-mode 4 --spare-calib holdout"
FIX="--pseudo-reload-aug"                                   # F1 (F2 = --kmeans-n-init 10 ở BASE)

run() { echo ">>> python -m model.bacon $*"; if [ -n "${DRYRUN:-}" ]; then return 0; fi; python -m model.bacon "$@"; }

case "$NAME" in
  # ---------------- T0.9: đo lại công bằng (3 seed mỗi cấu hình) ----------------
  t09_bacon)          run $BASE $DIAG --exp-name T09_BaCon_s${SEED} ;;
  t09_bacon_teacher)  run $BASE $DIAG $TEACHER --exp-name T09_BaConTeacher_s${SEED} ;;
  t09_v1full)         run $BASE $DIAG $CLSO $V1_FULL --exp-name T09_v1Full_s${SEED} ;;
  # ---------------- T0.8: oracle định tuyến lại (seed 0) ----------------
  t08_perfect)        run $BASE $DIAG $V1_FULL --oracle-reroute perfect --exp-name T08_oracle_perfect_s${SEED} ;;
  t08_noisy)          run $BASE $DIAG $V1_FULL --oracle-reroute noisy --oracle-recall 0.3 \
                          --oracle-false-frac 0.3 --exp-name T08_oracle_noisy_s${SEED} ;;
  # ---------------- Tầng A ----------------
  a0)  run $BASE $DIAG $V1_FULL $FIX --exp-name A0_v1fix_s${SEED} ;;
  a1)  run $BASE $DIAG $V1_FULL $FIX --proto-update sumcount --exp-name A1_sumcount_s${SEED} ;;
  a2)  run $BASE $DIAG $V1_FULL $FIX --proto-update sumcount --ownership --exp-name A2_ownership_s${SEED} ;;
  a3)  run $BASE $DIAG $V1_FULL $FIX --proto-update sumcount --ownership --pseudo-mode 4 \
           --exp-name A3_mode4_s${SEED} ;;
  # ---------------- Tầng B ----------------
  b1)  run $BASE $DIAG $V1_FULL $FIX --proto-update sumcount --ownership --pseudo-mode 4 \
           --spare-birth --exp-name B1_birth_s${SEED} ;;
  # ---------------- Đợt 2 (04/12): F5 + F6 + tập giữ ngoài; giống preset trong kaggle_push.py ----------------
  r2_v1fix)   run $BASE $DIAG $V1_FULL $R2 --mode1-tiebreak rotate --exp-name R2_v1fix_s${SEED} ;;
  r2_a3cal)   run $BASE $DIAG $V1_FULL $R2 $R2S --exp-name R2_a3cal_s${SEED} ;;
  r2_b2)      run $BASE $DIAG $V1_FULL $R2 $R2S --spare-birth --spare-birth-split-size 12 \
                  --spare-max-births 20 --exp-name R2_b2_s${SEED} ;;
  t08_veto)   run $BASE $DIAG $V1_FULL $R2 $R2S --oracle-reroute veto --exp-name T08_veto_s${SEED} ;;
  t08_purify) run $BASE $DIAG $V1_FULL $R2 $R2S --spare-birth --spare-max-births 20 \
                  --oracle-reroute purify --exp-name T08_purify_s${SEED} ;;
  # ---------------- kiểm tra code trên CPU (không cần GPU / dữ liệu) ----------------
  smoke) python tests/test_spare.py && python tests/smoke_train_cpu.py ;;
  *) echo "không biết thí nghiệm: $NAME"; exit 1 ;;
esac
