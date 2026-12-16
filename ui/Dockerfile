# syntax=docker/dockerfile:1
# The web UI: the Angular app built to static files, served by nginx, which also proxies /v1 to the api service,
# so the browser talks to one origin (no CORS) and the stream reaches it unbuffered.
#   docker compose up --build          ui + api + worker + redis (compose.yaml) -> http://127.0.0.1:8080
#
# compose passes docker/certs as the build context "certs": the root CA of a proxy that inspects TLS, for npm.

FROM node:24-alpine AS build
WORKDIR /ui
COPY --from=certs . /tmp/certs/
# 1. the dependencies: this layer survives every change of the code
COPY package.json package-lock.json ./
RUN cat /tmp/certs/*.crt /tmp/certs/*.pem > /tmp/extra-ca.pem 2>/dev/null; \
    if [ -s /tmp/extra-ca.pem ]; then export NODE_EXTRA_CA_CERTS=/tmp/extra-ca.pem; fi; \
    npm ci --no-audit --no-fund
# 2. the code, built for production
COPY . .
RUN npm run build

# nginx as a user without root, on port 8080
FROM nginxinc/nginx-unprivileged:stable-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /ui/dist/ui/browser /usr/share/nginx/html
EXPOSE 8080
