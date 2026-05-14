import sys
import os


class TeeLogger:
    def __init__(self, filename, mode='w'):
        self.terminal = sys.stdout
        self.terminal_err = sys.stderr
        self.log_file = open(filename, mode, encoding='utf-8')
        sys.stdout = self
        sys.stderr = self

    def write(self, message):
        try:
            self.terminal.write(message)
        except UnicodeEncodeError:
            self.terminal.write(message.encode('ascii', errors='replace').decode('ascii'))
        self.log_file.write(message)
        self.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        sys.stdout = self.terminal
        sys.stderr = self.terminal_err
        self.log_file.close()
