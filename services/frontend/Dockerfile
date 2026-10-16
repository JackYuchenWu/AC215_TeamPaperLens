# PaperLens frontend: Vite build -> static files served by nginx on port 80.
# Build context is the repo root (see docker-compose.yml): the About and Evaluation pages
# import committed results (data/metadata, artifacts/*/manifest.json, experiments/) at
# build time. The root .dockerignore sends only those files and this service.
FROM node:22.11.0-alpine AS build

WORKDIR /repo/services/frontend

# dependency layer first (cached unless package*.json change)
COPY services/frontend/package.json services/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY services/frontend/ ./
COPY data/metadata /repo/data/metadata
COPY artifacts /repo/artifacts
COPY experiments /repo/experiments

# The browser calls the API directly, so this is the API address as seen from the user's machine.
ARG VITE_API_BASE=http://localhost:8000
ENV VITE_API_BASE=$VITE_API_BASE
RUN npm run build

FROM nginx:1.27.3-alpine
COPY services/frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /repo/services/frontend/dist /usr/share/nginx/html
EXPOSE 80
