# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's private vulnerability reporting: open the
[Security tab](https://github.com/DrMeosch/translation-gateway/security) of this repository and choose
**Report a vulnerability**. Do not open a public issue or pull request for a vulnerability.

Include what is affected (the image tag or digest, or the file of this repository), how to reproduce it and what an
attacker could do with it. You will get an answer in the advisory, and a fix is published as a new image.

## Scope

- This repository: the gateway (`translation_gateway/`), the [Dockerfile](Dockerfile), the build and test scripts
  and the GitHub Actions workflow.
- The published images `ghcr.io/drmeosch/translation-gateway`, as far as the way they are built and configured is
  concerned.

A vulnerability in CTranslate2, an OPUS-MT model, a Python package, the CUDA libraries or an Ubuntu package should be
reported to that project (see [THIRD-PARTY.md](THIRD-PARTY.md)); a report here is welcome when the image needs an
update for it.

## Supported versions

The project is in alpha. Only the latest published images get fixes.

## Running the image safely

The gateway has no authentication. Do not expose its port to an untrusted network: keep it on a private network or
behind a proxy that checks API keys, as the [README](README.md#run) shows. The limits on the request size, the text
length and the queue (see the README) bound the memory and time one client can take, but not the number of requests.
