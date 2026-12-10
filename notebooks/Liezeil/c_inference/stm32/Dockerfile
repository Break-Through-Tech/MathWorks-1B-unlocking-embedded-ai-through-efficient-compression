# ARM cross-compiler + Renode emulator, kept in a container so nothing is installed on the host
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc-arm-none-eabi libnewlib-arm-none-eabi binutils-arm-none-eabi \
    ca-certificates curl libicu72

ADD --checksum=sha256:b5f3a084a760d9efb27655bf0e6e030b81a1265801ea1104e0fdf0ca43b5100e \
    https://github.com/renode/renode/releases/download/v1.17.1/renode-1.17.1.linux-arm64-portable.tar.gz /tmp/renode.tar.gz
RUN mkdir /opt/renode && tar -xzf /tmp/renode.tar.gz -C /opt/renode --strip-components=1 && rm /tmp/renode.tar.gz
