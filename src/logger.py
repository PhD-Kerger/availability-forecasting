import logging
from pathlib import Path


class AFLogger:
    """Centralized logger for Availability Forecasting operations"""
    
    _loggers = {}  # Class variable to store logger instances
    
    def __init__(self, name, log_file_path=None, log_level=logging.INFO):
        """
        Initialize logger with console and optional file output
        
        Args:
            name: Logger name (typically class name or module name)
            log_file_path: Path to log file (optional)
            log_level: Logging level (default: INFO)
        """
        self.name = name
        self.log_file_path = log_file_path
        self.log_level = log_level
        
        # Avoid duplicate loggers
        if name not in AFLogger._loggers:
            self.logger = self._setup_logger()
            AFLogger._loggers[name] = self.logger
        else:
            self.logger = AFLogger._loggers[name]
    
    def _setup_logger(self):
        """Setup logger with console and file handlers"""
        logger = logging.getLogger(self.name)
        
        # Avoid adding handlers multiple times
        if logger.handlers:
            return logger
        
        logger.setLevel(self.log_level)
        
        # Create formatter
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler (if log file path is provided)
        if self.log_file_path:
            log_file = Path(self.log_file_path)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        return logger
    
    def info(self, message, *args, **kwargs):
        """Log info message. Supports %-style lazy formatting args, like logging.Logger."""
        self.logger.info(message, *args, **kwargs)
    
    def warning(self, message, *args, **kwargs):
        """Log warning message. Supports %-style lazy formatting args, like logging.Logger."""
        self.logger.warning(message, *args, **kwargs)
    
    def error(self, message, *args, **kwargs):
        """Log error message. Supports %-style lazy formatting args, like logging.Logger."""
        self.logger.error(message, *args, **kwargs)
    
    def debug(self, message, *args, **kwargs):
        """Log debug message. Supports %-style lazy formatting args, like logging.Logger."""
        self.logger.debug(message, *args, **kwargs)
    
    def critical(self, message, *args, **kwargs):
        """Log critical message. Supports %-style lazy formatting args, like logging.Logger."""
        self.logger.critical(message, *args, **kwargs)
    
    @classmethod
    def get_logger(cls, name, log_file_path=None, log_level=logging.INFO):
        """
        Factory method to get or create a logger instance
        
        Args:
            name: Logger name
            log_file_path: Path to log file (optional)
            log_level: Logging level (default: INFO)
        
        Returns:
            AFLogger instance
        """
        return cls(name, log_file_path, log_level)