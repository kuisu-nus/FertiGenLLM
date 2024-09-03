import logging
import os

rank = int(os.environ.get('RANK', 0))
local_rank = int(os.environ.get('LOCAL_RANK', 0))

def is_main_process():
    flag = rank == 0 and local_rank == 0
    dist_url = "tcp://%s:%s" % (os.environ['MASTER_ADDR'], os.environ['MASTER_PORT'])
    print('**************| distributed init (rank {}): {}, gpu {}; flag: {}; ********'.format(
        rank, dist_url, local_rank, flag))
    return flag


if is_main_process():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s.%(msecs)d|pid(%(process)d)|%(threadName)s|%(filename)s:%(lineno)d|%(levelname)s|%(message)s',
    )
    logger = logging.getLogger("ConsoleGenomicsLLM")
    logger.setLevel(logging.INFO)
else:
    logger = logging.getLogger("NoneLogGenomicsLLM")
    logger.setLevel(logging.ERROR)


def init_logger(svr_name, log_path=None, log_level=logging.INFO, svr_num=None):
    os.makedirs(log_path, exist_ok=True)
    global logger
    if is_main_process():
        if log_path is not None and rank == 0:
            logging.basicConfig(
                level=logging.INFO,
                filename=f"{log_path}/{svr_name}.log",
                format='%(asctime)s.%(msecs)d|pid(%(process)d)|%(threadName)s|%(filename)s:%(lineno)d|%(levelname)s|%(message)s',
            )
            logger = logging.getLogger(svr_name)
            logger.setLevel(log_level)
            file_handler = logging.FileHandler(f"{log_path}/{svr_name}.log")
            file_handler.setFormatter(
                logging.Formatter(
                    f"%(asctime)s.%(msecs)d|pid(%(process)d)|{svr_name}_{svr_num}|%(threadName)s|%(filename)s:%(lineno)d|%(levelname)s|%(message)s",
                    "%Y-%m-%d %H:%M:%S"
                )
            )
            logger.addHandler(file_handler)
    else:
        logger.setLevel(logging.ERROR)
        logger.handlers.clear()

    return logger

#
# class BILogger:
#
#     def __init__(self):
#         self.logger = logging.getLogger("bi")
#         self.logger.setLevel(logging.DEBUG)
#         self.stream_handler = logging.StreamHandler()
#         self.logger.addHandler(self.stream_handler)
#
#     @classmethod
#     def init_bi_logger_from_path(cls, svr_name, bi_log_path, log_level=logging.INFO, svr_num=None):
#         os.makedirs(bi_log_path, exist_ok=True)
#         global bi_logger
#         file_handler = logging.handlers.TimedRotatingFileHandler(f"{bi_log_path}/{svr_name}_{rank}.log", 'H', 1,
#                                                                  0)
#         file_handler.suffix = "%Y%m%d%H"
#         bi_logger.logger.addHandler(file_handler)
#         bi_logger.logger.removeHandler(bi_logger.stream_handler)
#
#     def log(self, msg: message, log_level=logging.INFO):
#         # TODO TimedRotatingFileHandler只能写入字符串，不能写入bytes，以后如果切换成别的handler再试试
#         # info_msg = Pkg(protocol_header=ProtocolHeader(msg.CMD, msg.ByteSize(), int(time.time() * 1000)),
#         #                protocol_body_bytes=msg.SerializeToString()).pack()
#         self.logger.info(MessageToDict(msg, False, True))
#
#
# bi_logger = None
