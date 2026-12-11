FROM golang:1.25-bookworm AS build
ARG RELEASE=RELEASE.2025-10-15T17-29-55Z
RUN git clone --depth=1 --branch "$RELEASE" https://github.com/minio/minio.git /src
WORKDIR /src
RUN CGO_ENABLED=0 go build -trimpath -o /out/minio .
FROM debian:bookworm-slim
COPY --from=build /out/minio /usr/local/bin/minio
RUN useradd --system --uid 10002 storage && mkdir /data && chown storage /data
COPY --from=build /src/LICENSE /usr/share/doc/minio/LICENSE
USER storage
ENTRYPOINT ["minio"]
