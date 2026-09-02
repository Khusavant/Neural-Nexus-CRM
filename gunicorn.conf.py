"""
gunicorn.conf.py

Production configuration for Render / cloud deployment.
Restricts worker count to 1 to prevent memory multiplication on 512 MB instances.
"""
import os

workers = 1
threads = 2
worker_class = "uvicorn.workers.UvicornWorker"
bind = f"0.0.0.0:{os.environ.get('PORT', '10000')}"
timeout = 120
keepalive = 65
