# Stage 1: build the static bundle
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
# VITE_MOCK=1 bakes in the sample response so the UI runs without a backend
ARG VITE_MOCK=0
ENV VITE_MOCK=$VITE_MOCK
RUN npm run build

# Stage 2: serve it with nginx and proxy the API.
# The nginx image renders /etc/nginx/templates/*.template with envsubst at start, so the API
# address is a runtime setting: API_UPSTREAM (and DNS_RESOLVER for name lookups).
#   Docker Compose: API_UPSTREAM=http://api-service:8000  DNS_RESOLVER=127.0.0.11   (the defaults)
#   Cloud Run:      API_UPSTREAM=http://127.0.0.1:8000    (api container in the same service)
FROM nginx:alpine
ENV API_UPSTREAM=http://api-service:8000 \
    DNS_RESOLVER=127.0.0.11
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
