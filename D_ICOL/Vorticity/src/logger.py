import os
import time
import sys
import logging
import atexit
from pathlib import Path
from typing import Tuple, Optional

class StreamToLogger:
    ""
    def __init__(self, logger: logging.Logger, level: int, orig_stream):
        self.logger = logger
        self.level = level
        self.orig_stream = orig_stream
        self._buffer = ''

    def write(self, message: str):

        try:
            self.orig_stream.write(message)
        except Exception:
            pass


        self._buffer += message
        while '\n' in self._buffer:
            line, self._buffer = self._buffer.split('\n', 1)
            if line.strip() != '':
                self.logger.log(self.level, line)

    def flush(self):
        try:
            if self._buffer.strip() != '':
                self.logger.log(self.level, self._buffer)
        finally:
            self._buffer = ''
            try:
                self.orig_stream.flush()
            except Exception:
                pass

    def isatty(self):
        return False

class LoggerManager:
    def __init__(self, base_folder: str = 'logs', jobname: str = 'log', redirect_stdout: bool = True):
        self.base_folder = base_folder
        self.jobname = jobname
        self.redirect_stdout = redirect_stdout
        self.log_dir = None
        self.log_file_path = None
        self.logger: Optional[logging.Logger] = None
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        self._setup()
        atexit.register(self.close)

    def _setup(self):
        timestamp = time.strftime("%Y%m%d_%H_%M_%S")
        self.log_dir = os.path.join(self.base_folder, f"{self.jobname}_{timestamp}")
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        print(f"Logging to directory: {self.log_dir}")
        self.ckpt_dir = os.path.join(self.log_dir, 'checkpoints')
        os.makedirs(self.ckpt_dir, exist_ok=True)
        print(f"Checkpoints will be saved to: {self.ckpt_dir}")

        self.log_file_path = os.path.join(self.log_dir, 'output.log')


        logger = logging.getLogger(f"{self.jobname}_{timestamp}")
        logger.setLevel(logging.DEBUG)

        logger.handlers = []

        fh = logging.FileHandler(self.log_file_path, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        self.logger = logger

        if self.redirect_stdout:
            sys.stdout = StreamToLogger(self.logger, logging.INFO, self._orig_stdout)
            sys.stderr = StreamToLogger(self.logger, logging.ERROR, self._orig_stderr)

    def get_logger(self) -> logging.Logger:
        return self.logger

    def get_log_dir(self) -> str:
        return self.log_dir
    def get_ckpt_dir(self) -> str:
        return self.ckpt_dir

    def close(self):

        try:
            if sys.stdout is not self._orig_stdout:
                sys.stdout = self._orig_stdout
            if sys.stderr is not self._orig_stderr:
                sys.stderr = self._orig_stderr
        except Exception:
            pass

        if self.logger:
            handlers = list(self.logger.handlers)
            for h in handlers:
                try:
                    h.flush()
                    h.close()
                except Exception:
                    pass
                try:
                    self.logger.removeHandler(h)
                except Exception:
                    pass

def setup_logger(base_folder: str = 'logs', jobname: str = 'log', redirect_stdout: bool = True) -> Tuple[logging.Logger, str]:
    ""
    mgr = LoggerManager(base_folder=base_folder, jobname=jobname, redirect_stdout=redirect_stdout)
    return mgr.get_logger(), mgr.get_log_dir(), mgr.get_ckpt_dir()


def setup_ddp_child_logger(log_dir: str, rank: int = 0):
    ""
    if rank != 0:

        return

    log_file = os.path.join(log_dir, 'output.log')


    logger = logging.getLogger(f'ddp_rank_{rank}')
    logger.setLevel(logging.INFO)
    logger.handlers = []


    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(formatter)
    logger.addHandler(fh)


    orig_stdout = sys.stdout
    orig_stderr = sys.stderr


    sys.stdout = StreamToLogger(logger, logging.INFO, orig_stdout)
    sys.stderr = StreamToLogger(logger, logging.ERROR, orig_stderr)

