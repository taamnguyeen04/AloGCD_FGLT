"""Hạ tầng log để debug (không ảnh hưởng huấn luyện).

Gắn vào args ở đầu train_dual:  args.dbg = RunDebugger(args)

Những gì nó làm:
  * debug/events.jsonl : mỗi sự kiện 1 dòng JSON (epoch, tag, số liệu) — đọc lại
    bằng pandas: pd.read_json(path, lines=True)
  * debug/run_info.json: toàn bộ args + phiên bản thư viện + git commit + GPU
  * timer(name)        : đo thời gian từng khối, in dòng [TIMER]
  * check_finite(...)  : bắt loss NaN/Inf, in [NAN-GUARD] kèm chi tiết batch
  * save_json(...)     : ghi file JSON an toàn (ghi tạm rồi đổi tên) để
                         test_history.json / pseudo_events.json không bao giờ
                         bị hỏng nếu run chết giữa chừng

Mức log (--debug-level):
  0 = chỉ log cũ của repo
  1 = (mặc định) + tóm tắt mỗi epoch, chẩn đoán mỗi lần test, events.jsonl
  2 = + thống kê tensor mỗi print_freq batch (nặng hơn, dùng khi đang săn lỗi)
"""

import json
import math
import os
import time
from contextlib import contextmanager


def _to_jsonable(o):
    """Chuyển tensor / numpy / set về kiểu JSON được."""
    try:
        import numpy as np
        import torch
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
    except Exception:
        pass
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, range):
        return list(o)
    return str(o)


def atomic_json_dump(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, default=_to_jsonable, indent=None)
    os.replace(tmp, path)


class RunDebugger:
    def __init__(self, args):
        self.args = args
        self.level = int(getattr(args, 'debug_level', 1) or 0)
        base = getattr(args, 'log_dir', None) or '.'
        self.dir = os.path.join(base, 'debug')
        os.makedirs(self.dir, exist_ok=True)
        self.events_path = os.path.join(self.dir, 'events.jsonl')
        self.timer_totals = {}
        self.nan_count = 0
        self.nan_stop = bool(getattr(args, 'debug_nan_stop', False))

    # ------------------------------------------------------------------
    def log(self, msg, level=1):
        if self.level >= level:
            self.args.logger.info(msg)

    def event(self, event_name, /, **fields):
        """Ghi 1 dòng JSON vào debug/events.jsonl (luôn ghi khi level >= 1).
        Cột 'event' = tên sự kiện; fields có thể chứa bất kỳ key nào."""
        if self.level < 1:
            return
        rec = {'time': round(time.time(), 2),
               'epoch': int(getattr(self.args, 'current_epoch', -1))}
        rec.update(fields)
        rec['event'] = event_name
        try:
            with open(self.events_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, default=_to_jsonable) + '\n')
        except Exception as e:  # không bao giờ làm chết run vì log
            self.args.logger.warning(f'[DBG] event write failed: {e}')

    @contextmanager
    def timer(self, name, log=True):
        t0 = time.time()
        try:
            yield
        finally:
            dt = time.time() - t0
            self.timer_totals[name] = self.timer_totals.get(name, 0.0) + dt
            if log and self.level >= 1:
                self.args.logger.info(f'[TIMER] {name}: {dt:.1f}s '
                                      f'(cumulative {self.timer_totals[name] / 60:.1f} min)')

    # ------------------------------------------------------------------
    def check_finite(self, epoch, batch_idx, losses, extra=None):
        """losses: dict tên -> float. Trả True nếu mọi giá trị hữu hạn."""
        bad = {k: v for k, v in losses.items()
               if v is not None and not math.isfinite(float(v))}
        if not bad:
            return True
        self.nan_count += 1
        self.args.logger.error(
            f'[NAN-GUARD] epoch {epoch} batch {batch_idx}: non-finite loss {bad} | '
            f'all={ {k: (round(float(v), 4) if v is not None else None) for k, v in losses.items()} } '
            f'| occurrences so far={self.nan_count}')
        if extra:
            self.args.logger.error(f'[NAN-GUARD] context: {extra}')
        self.event('nan_guard', batch=int(batch_idx), bad=bad, losses=losses, extra=extra)
        if self.nan_stop:
            raise FloatingPointError(f'Non-finite loss at epoch {epoch} batch {batch_idx}: {bad}')
        return False

    # ------------------------------------------------------------------
    def dump_run_info(self):
        args = self.args
        info = {'argv': None, 'args': {}, 'env': {}}
        try:
            import sys
            info['argv'] = sys.argv
        except Exception:
            pass
        for k, v in sorted(vars(args).items()):
            if k.startswith('_') or k in ('logger', 'dbg'):
                continue
            try:
                json.dumps(v, default=_to_jsonable)
                info['args'][k] = v
            except Exception:
                info['args'][k] = str(v)
        env = info['env']
        try:
            import torch
            env['torch'] = torch.__version__
            env['cuda_available'] = torch.cuda.is_available()
            if torch.cuda.is_available():
                env['gpu'] = torch.cuda.get_device_name(0)
        except Exception:
            pass
        for mod in ('sklearn', 'numpy', 'scipy', 'torchvision'):
            try:
                env[mod] = __import__(mod).__version__
            except Exception:
                pass
        try:
            import subprocess
            here = os.path.dirname(os.path.abspath(__file__))
            env['git_commit'] = subprocess.check_output(
                ['git', 'rev-parse', '--short', 'HEAD'], cwd=here,
                stderr=subprocess.DEVNULL).decode().strip()
            env['git_dirty'] = bool(subprocess.check_output(
                ['git', 'status', '--porcelain'], cwd=here,
                stderr=subprocess.DEVNULL).decode().strip())
        except Exception:
            env['git_commit'] = 'unknown'
        try:
            import socket
            env['host'] = socket.gethostname()
        except Exception:
            pass
        path = os.path.join(self.dir, 'run_info.json')
        try:
            atomic_json_dump(path, info)
            args.logger.info(f'[RUN-INFO] git={env.get("git_commit")} dirty={env.get("git_dirty")} '
                             f'torch={env.get("torch")} sklearn={env.get("sklearn")} '
                             f'gpu={env.get("gpu", "cpu")} -> {path}')
        except Exception as e:
            args.logger.warning(f'[RUN-INFO] failed: {e}')

    def save_json(self, fname, obj):
        """Ghi JSON vào thư mục log của run (cùng chỗ test_history.json)."""
        path = os.path.join(getattr(self.args, 'log_dir', '.'), fname)
        try:
            atomic_json_dump(path, obj)
        except Exception as e:
            self.args.logger.warning(f'[DBG] save_json {fname} failed: {e}')
        return path


def tensor_stats(t):
    """Thống kê nhanh 1 tensor (dùng ở --debug-level 2)."""
    import torch
    t = t.detach().float()
    finite = torch.isfinite(t)
    n_bad = int((~finite).sum())
    tf = t[finite] if n_bad else t
    if tf.numel() == 0:
        return {'n': int(t.numel()), 'n_nonfinite': n_bad}
    return {'n': int(t.numel()), 'n_nonfinite': n_bad,
            'mean': round(float(tf.mean()), 5), 'std': round(float(tf.std()) if tf.numel() > 1 else 0.0, 5),
            'min': round(float(tf.min()), 5), 'max': round(float(tf.max()), 5)}
