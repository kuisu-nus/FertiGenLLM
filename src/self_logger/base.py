import os
import logging
from logging.handlers import TimedRotatingFileHandler

from google.protobuf import message
from google.protobuf.json_format import MessageToDict


# TODO 交流一下init_logger，BILogger的功能，改变静音方法
class SilentLog:
    def __init__(self):
        pass

    def info(self, *args, **kwargs):
        pass

    def setLevel(self, *args, **kwargs):
        pass

    def addHandler(self, *args, **kwargs):
        pass


def set_log():
    local_rank = int(os.environ.get('LOCAL_RANK', 0))

    if local_rank == 0:
        logger = logging.getLogger("chat")
        logger.setLevel(logging.INFO)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        svr_num = os.getpid()
        console_handler.setFormatter(logging.Formatter(
            f"%(asctime)s.%(msecs)d|pid(%(process)d)|{svr_num}|%(threadName)s|%(filename)s:%(lineno)d|%(levelname)s|%(message)s",
            "%Y-%m-%d %H:%M:%S"))

        logger.addHandler(console_handler)

    else:
        logger = SilentLog()
    return logger


logger = set_log()


def init_logger(svr_name, log_path, svr_num=None):
    # 支持多级目录创建，允许目录存在
    os.makedirs(log_path, exist_ok = True)

    global logger

    if svr_num is None:
        svr_num = os.getpid()
    file_handler = logging.handlers.TimedRotatingFileHandler(f"{log_path}/{svr_name}_{svr_num}.log", 'H', 1, 0)
    file_handler.suffix = "%Y%m%d%H"
    file_handler.setFormatter(logging.Formatter(
        f"%(asctime)s.%(msecs)d|pid(%(process)d)|{svr_name}_{svr_num}|%(threadName)s|%(filename)s:%(lineno)d|%(levelname)s|%(message)s",
        "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(file_handler)


class BILogger:

    def __init__(self):
        self.logger = logging.getLogger("bi")
        self.logger.setLevel(logging.DEBUG)
        self.stream_handler = logging.StreamHandler()
        self.logger.addHandler(self.stream_handler)

    @classmethod
    def init_bi_logger_from_path(cls, svr_name, bi_log_path, svr_num=None):
        # 支持多级目录创建，允许目录存在
        os.makedirs(bi_log_path, exist_ok = True)
        global bi_logger
        file_handler = logging.handlers.TimedRotatingFileHandler(f"{bi_log_path}/{svr_name}_{svr_num}.log", 'H', 1, 0)
        file_handler.suffix = "%Y%m%d%H"
        bi_logger.logger.addHandler(file_handler)
        bi_logger.logger.removeHandler(bi_logger.stream_handler)

    def log(self, msg: message):
        # TODO TimedRotatingFileHandler只能写入字符串，不能写入bytes，以后如果切换成别的handler再试试
        # info_msg = Pkg(protocol_header=ProtocolHeader(msg.CMD, msg.ByteSize(), int(time.time() * 1000)),
        #                protocol_body_bytes=msg.SerializeToString()).pack()
        self.logger.info(MessageToDict(msg, False, True))


bi_logger = BILogger()
