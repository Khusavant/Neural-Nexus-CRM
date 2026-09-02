FROM node:20-alpine AS builder

WORKDIR /app

# Build arg for API URL (passed during docker-compose build)
ARG VITE_API_BASE_URL=http://localhost:8000

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# Override VITE_API_BASE_URL in .env for the build
# This ensures the built React app points to the backend in Docker
RUN if [ -f .env ]; then \
      sed -i "s|^VITE_API_BASE_URL=.*|VITE_API_BASE_URL=$VITE_API_BASE_URL|" .env; \
    else \
      echo "VITE_API_BASE_URL=$VITE_API_BASE_URL" > .env; \
    fi

RUN npm run build

FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
EXPOSE 80
