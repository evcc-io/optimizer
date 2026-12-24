# Install uv
FROM python:3.14-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
# the runtime stage copies only the venv: fail here if the image python does not satisfy requires-python
ENV UV_PYTHON_DOWNLOADS=never

# Change the working directory to the `app` directory
WORKDIR /app

# Install dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-editable --no-group dev

# Copy the project into the intermediate image
ADD . /app

# Sync the project
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable --no-group dev

# TODO CBC 3.0: point at the release asset and its checksum once it is published, the version check
# below fails until then
ADD --checksum=sha256:86d52bb5634203826f213a09cba83394623a1c44eecc75caed2a553a9ac642fa \
    https://github.com/coin-or/Cbc/releases/download/releases%2F2.10.13/Cbc-releases.2.10.13-x86_64-ubuntu22-gcc1140-static.tar.gz \
    /tmp/cbc.tar.gz

FROM python:3.14-slim

# Create non-root user
RUN groupadd -r app && useradd -r -g app -s /bin/false app

# Copy the environment, but not the source code
COPY --from=builder --chown=app:app /app/.venv /app/.venv

ARG TARGETARCH

# pulp 4 no longer bundles a solver and resolves `cbc` from PATH. The cbcbox wheel of the
# pulp[cbc] extra is not used: it ships a CBC devel build that solves the captured requests
# 1.5 to 3 times slower than the release builds. Both architectures need CBC 3.0: older builds call
# feasible models infeasible (Cbc#828).
# TODO CBC 3.0: arm64 still installs Debian's 2.10 package, it needs a 3.0 build
RUN --mount=from=builder,source=/tmp/cbc.tar.gz,target=/tmp/cbc.tar.gz set -eu; \
    if [ "$TARGETARCH" = "amd64" ]; then \
        tar -xzf /tmp/cbc.tar.gz -C /usr/local ./bin/cbc; \
    else \
        apt-get update -qq && apt-get install -y -qq --no-install-recommends coinor-cbc \
            && rm -rf /var/lib/apt/lists/*; \
    fi; \
    echo | "$(/app/.venv/bin/python -c 'import pulp; print(pulp.COIN_CMD().path)')" | grep -q 'CBC v3\.'

# Run the application
ENV PYTHONUNBUFFERED=1
ENV OPTIMIZER_TIME_LIMIT=10
ENV OPTIMIZER_NUM_THREADS=1
# the access log is the only source of per request latency, keep the format lean.
# the config module reaps solvers left behind by a killed worker, see gunicorn_conf.py
# the control socket would go to the missing home of the app user and nothing uses it
ENV GUNICORN_CMD_ARGS="--workers 4 --max-requests 32 --no-control-socket --config python:optimizer.gunicorn_conf --access-logfile - --access-logformat '%(m)s %(U)s %(s)s %(D)s'"
USER app
CMD ["/app/.venv/bin/gunicorn", "--bind", "0.0.0.0:7050", "optimizer.app:app"]
