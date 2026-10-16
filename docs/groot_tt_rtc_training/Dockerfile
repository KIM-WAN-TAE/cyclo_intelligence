ARG TRAIN_BASE_IMAGE=robotis/groot-zenoh:1.3.4-arm64
FROM ${TRAIN_BASE_IMAGE}
USER root
WORKDIR /opt/Isaac-GR00T
COPY . /opt/Isaac-GR00T
RUN sed -i 's/requires-python = "==3.10.\*"/requires-python = ">=3.10"/' pyproject.toml \
    && python -m pip install --no-deps -e .
ENV PYTHONPATH=/opt/Isaac-GR00T
ENTRYPOINT ["/bin/bash"]
