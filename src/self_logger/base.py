import logging
import os
from logging.handlers import TimedRotatingFileHandler

from google.protobuf import message
from google.protobuf.json_format import MessageToDict
import torch.distributed as dist

local_rank = os.getenv("LOCAL_RANK", 0)
logger = logging.getLogger("chat")
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(
    logging.Formatter(
        "%(asctime)s.%(msecs)d|pid(%(process)d)|%(threadName)s|%(pathname)s|%(filename)s:%(lineno)d|%(levelname)s|%(message)s",
        "%Y-%m-%d %H:%M:%S"
    )
)
logger.handlers.clear()
logger.addHandler(stream_handler)


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


if is_main_process():
    logger.setLevel(logging.INFO)
else:
    logger.setLevel(logging.WARNING)


def init_logger(svr_name, log_path, log_level=logging.INFO, svr_num=None):
    if not os.path.exists(log_path):
        try:
            os.mkdir(log_path)
        except FileExistsError:
            # 多进程竞争，很高概率报错，这里无所谓谁创建，有就行
            pass

    global logger
    logger = logging.getLogger("chat")
    if is_main_process():
        logger.setLevel(log_level)
    else:
        logger.setLevel(logging.WARNING)

    if svr_num is None:
        svr_num = os.getpid()
    file_handler = logging.handlers.TimedRotatingFileHandler(f"{log_path}/{svr_name}_{local_rank}.log", 'H', 1, 0)
    file_handler.suffix = "%Y%m%d%H"
    file_handler.setFormatter(
        logging.Formatter(
            f"%(asctime)s.%(msecs)d|pid(%(process)d)|{svr_name}_{svr_num}|%(threadName)s|%(filename)s:%(lineno)d|%(levelname)s|%(message)s",
            "%Y-%m-%d %H:%M:%S"
        )
    )
    logger.addHandler(file_handler)


class BILogger():

    def __init__(self):
        self.logger = logging.getLogger("bi")
        self.logger.setLevel(logging.DEBUG)
        self.stream_handler = logging.StreamHandler()
        self.logger.addHandler(self.stream_handler)

    @classmethod
    def init_bi_logger_from_path(cls, svr_name, bi_log_path, log_level=logging.INFO, svr_num=None):
        if not os.path.exists(bi_log_path):
            try:
                os.mkdir(bi_log_path)
            except FileExistsError:
                # 多进程竞争，很高概率报错，这里无所谓谁创建，有就行
                pass
        global bi_logger
        file_handler = logging.handlers.TimedRotatingFileHandler(f"{bi_log_path}/{svr_name}_{local_rank}.log", 'H', 1,
                                                                 0)
        file_handler.suffix = "%Y%m%d%H"
        bi_logger.logger.addHandler(file_handler)
        bi_logger.logger.removeHandler(bi_logger.stream_handler)

    def log(self, msg: message, log_level=logging.INFO):
        # TODO TimedRotatingFileHandler只能写入字符串，不能写入bytes，以后如果切换成别的handler再试试
        # info_msg = Pkg(protocol_header=ProtocolHeader(msg.CMD, msg.ByteSize(), int(time.time() * 1000)),
        #                protocol_body_bytes=msg.SerializeToString()).pack()
        self.logger.info(MessageToDict(msg, False, True))


bi_logger = BILogger()
