FROM apache/airflow:2.9.3
USER root
COPY --from=docker:27-cli /usr/local/bin/docker /usr/local/bin/docker
USER airflow
