import logging

LOG_DIR = 'logs'

def create_log_file(log_file):
    import os
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)
    return os.path.join(LOG_DIR, log_file)

def setup_logger(name, log_file='shared_data.log'):
    logger = logging.getLogger(name)
    # Prevents duplicate handlers if called multiple times

    create_log_file(log_file)

    if not logger.handlers:                
        logger.setLevel(logging.DEBUG)
        # Create file handler
        f_handler = logging.FileHandler(log_file)
        f_handler.setLevel(logging.INFO)
        # Create formatters and add it to handlers
        f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        f_handler.setFormatter(f_format)
        # Add handlers to the logger
        logger.addHandler(f_handler)
    return logger