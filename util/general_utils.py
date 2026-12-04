import os
import torch
import inspect

from datetime import datetime
try:
    from loguru import logger
except ImportError:
    import logging as _logging

    class _StdlibLogger:
        """Minimal drop-in fallback when loguru is unavailable (e.g. offline Kaggle)."""
        def __init__(self):
            self._log = _logging.getLogger('bacon')
            self._log.setLevel(_logging.INFO)
            if not self._log.handlers:
                h = _logging.StreamHandler()
                h.setFormatter(_logging.Formatter('%(asctime)s | %(levelname)-8s | %(message)s'))
                self._log.addHandler(h)

        def add(self, path, *args, **kwargs):
            fh = _logging.FileHandler(path, encoding='utf-8')
            fh.setFormatter(_logging.Formatter('%(asctime)s | %(levelname)-8s | %(message)s'))
            self._log.addHandler(fh)

        def info(self, msg, *args, **kwargs):
            self._log.info(str(msg).format(*args, **kwargs) if (args or kwargs) else msg)

        def warning(self, msg, *args, **kwargs):
            self._log.warning(str(msg).format(*args, **kwargs) if (args or kwargs) else msg)

        def error(self, msg, *args, **kwargs):
            self._log.error(str(msg).format(*args, **kwargs) if (args or kwargs) else msg)

        def debug(self, msg, *args, **kwargs):
            self._log.debug(str(msg).format(*args, **kwargs) if (args or kwargs) else msg)

    logger = _StdlibLogger()
# from torch.utils.tensorboard import SummaryWriter

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):

        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):

        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def init_experiment(args, runner_name=None, exp_id=None):

    args.cuda = torch.cuda.is_available()

    if getattr(args, 'use_exact_exp_root', False):
        log_dir = os.path.join(args.exp_root, 'logs')
        tensorboard_dir = os.path.join(args.exp_root, 'tensorboard')
        model_root_dir = os.path.join(args.exp_root, 'checkpoints')
    else:
        # Get filepath of calling script
        if runner_name is None:
            runner_name = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe()))).split(".")[-2:]

        root_dir = os.path.join(args.exp_root, *runner_name)

        if not os.path.exists(root_dir):
            os.makedirs(root_dir)

        # Either generate a unique experiment ID, or use one which is passed
        if exp_id is None:

            if args.exp_name is None:
                raise ValueError("Need to specify the experiment name")
            # Unique identifier for experiment (use '-' instead of '|' for Windows compatibility)
            now = '{}_({:02d}.{:02d}.{}_-_'.format(args.exp_name, datetime.now().day, datetime.now().month, datetime.now().year) + \
                  datetime.now().strftime("%S.%f")[:-3] + ')'

            log_dir = os.path.join(root_dir, 'log', now)
            while os.path.exists(log_dir):
                now = '({:02d}.{:02d}.{}_-_'.format(datetime.now().day, datetime.now().month, datetime.now().year) + \
                      datetime.now().strftime("%S.%f")[:-3] + ')'

                log_dir = os.path.join(root_dir, 'log', now)

        else:

            log_dir = os.path.join(root_dir, 'log', f'{exp_id}')
            
        tensorboard_dir = log_dir
        model_root_dir = os.path.join(log_dir, 'checkpoints')

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
        
    logger.add(os.path.join(log_dir, 'log.txt'))
    args.logger = logger
    args.log_dir = log_dir

    # Instantiate directory to save models to
    if not os.path.exists(model_root_dir):
        os.makedirs(model_root_dir)

    args.model_dir = model_root_dir
    args.model_path = os.path.join(args.model_dir, 'model.pt')

    print(f'Experiment saved to: {args.log_dir}')

    if not os.path.exists(tensorboard_dir):
        os.makedirs(tensorboard_dir)
    try:
        from torch.utils.tensorboard import SummaryWriter
        args.writer = SummaryWriter(log_dir=tensorboard_dir)
    except Exception:
        class _NoOpWriter:
            def add_scalar(self, *a, **k): pass
            def add_scalars(self, *a, **k): pass
            def add_hparams(self, *a, **k): pass
            def flush(self): pass
            def close(self): pass
        args.writer = _NoOpWriter()

    hparam_dict = {}

    for k, v in vars(args).items():
        if isinstance(v, (int, float, str, bool, torch.Tensor)):
            hparam_dict[k] = v

    # args.writer.add_hparams(hparam_dict=hparam_dict, metric_dict={})
    # hparam_dict = {}
    #
    # for k, v in vars(args).items():
    #     if isinstance(v, (int, float, str, bool, torch.Tensor)):
    #         hparam_dict[k] = v

    print(runner_name)
    print(args)

    return args