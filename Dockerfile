# The environment: Debian 13, Python 3.13 and the packages of requirements.txt. Code, data and results stay outside.
FROM python:3.13.13-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
WORKDIR /code
