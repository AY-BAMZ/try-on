# gunicorn.conf.py – production config for g4dn.xlarge
# Run:  gunicorn -c gunicorn.conf.py main:app

import multiprocessing

# Single worker – one GPU pipeline fills 16 GB VRAM
workers = 1
worker_class = "uvicorn.workers.UvicornWorker"
bind = "0.0.0.0:8000"

# Timeouts generous for 15-30 s inference
timeout = 300
graceful_timeout = 120
keepalive = 5

# Logging
accesslog = "-"
errorlog = "-"
loglevel = "info"

# Pre-load app so model is shared (COW fork)
preload_app = True
